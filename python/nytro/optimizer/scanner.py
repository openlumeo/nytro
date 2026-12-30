"""Conservative source transformer for a small set of numeric loop shapes.

The generated fast path is deliberately only a dispatch point.  The injected
``__nytro_try_loop`` implementation owns all exact-type and range guards; a
``None`` result always executes the original Python statements.
"""

from __future__ import annotations

import ast
import copy
import keyword
import re


def _name(node: ast.AST, value: str) -> bool:
    return isinstance(node, ast.Name) and node.id == value


def _assigns_name(stmt: ast.stmt, name: str) -> bool:
    return isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and _name(stmt.targets[0], name)


def _read_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _bound_names(tree: ast.AST) -> set[str]:
    names = {
        n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name.split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names


def _fresh(source: str, filename: str) -> str:
    used = set(re.findall(r"\b[A-Za-z_]\w*\b", source))
    stem = "__nytro_scan_" + re.sub(r"\W+", "_", filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]).strip("_")
    if not stem.strip("_") or keyword.iskeyword(stem):
        stem = "__nytro_scan"
    candidate = stem
    index = 0
    while candidate in used or keyword.iskeyword(candidate):
        index += 1
        candidate = f"{stem}_{index}"
    return candidate


def _safe_scope(tree: ast.Module, target: ast.stmt, consumed: set[str]) -> bool:
    """Reject dynamic scope and any post-loop observation of loop bindings."""
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    scope: ast.AST = target
    while scope in parents and not isinstance(
        scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.Module)
    ):
        scope = parents[scope]
    # Do not specialize module level loops: their bindings and globals are
    # externally observable and their execution timing is import behavior.
    if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    body = scope.body
    for node in ast.walk(scope):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            return False
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in {"locals", "globals", "vars", "eval", "exec", "getattr", "setattr", "delattr"}
        ):
            return False
        if isinstance(node, ast.Attribute) and node.attr in {
            "f_locals",
            "f_globals",
            "_getframe",
            "currentframe",
            "settrace",
            "setprofile",
        }:
            return False
    if target not in body:
        return False
    pos = body.index(target)
    # A loop's bindings are observable after it; allow only bindings proven
    # unused by the remainder of this straight-line scope.
    bound = consumed
    # A closure defined before the loop can still observe the old binding
    # after the fast path. It is unsafe even when the closure call is later.
    for node in ast.walk(scope):
        if node is scope:
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            if _read_names(node) & bound:
                return False
    for stmt in body[pos + 1 :]:
        if (
            _read_names(stmt)
            | {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Del)}
        ) & bound:
            return False
    # The accumulator is intentionally consumed after the branch.
    return True


def _function_for(tree: ast.Module, target: ast.stmt) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    node: ast.AST = target
    while node in parents:
        node = parents[node]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ancestor = node
            while ancestor in parents:
                ancestor = parents[ancestor]
                if isinstance(ancestor, ast.ClassDef):
                    return None
                if isinstance(ancestor, ast.Module):
                    break
            return node
        if isinstance(node, (ast.Lambda, ast.ClassDef)):
            return None
    return None


def _safe_arguments(tree: ast.Module, loop: ast.For, rows: str, arg: ast.expr, kind: str) -> bool:
    fn = _function_for(tree, loop)
    if fn is None:
        return False
    if "__nytro_try_loop" in _bound_names(tree):
        return False
    params = {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}
    if fn.args.vararg:
        params.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        params.add(fn.args.kwarg.arg)
    loop_names = {
        n.id for n in ast.walk(loop.target) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    if loop_names & params:
        return False
    if rows not in params:
        return False
    if not isinstance(arg, (ast.Name, ast.Constant)):
        return False
    # The iterable parameter is read directly and must remain unmodified.
    if any(
        isinstance(n, ast.Name) and n.id == rows and isinstance(n.ctx, (ast.Store, ast.Del))
        for n in ast.walk(fn)
    ):
        return False
    if isinstance(arg, ast.Name):
        stores = [
            n
            for n in ast.walk(fn)
            if isinstance(n, ast.Name) and n.id == arg.id and isinstance(n.ctx, (ast.Store, ast.Del))
        ]
        if arg.id in params:
            if stores:
                return False
        else:
            # Permit a stable local such as ``model`` unpacked from a single
            # assignment before this loop; reject reassignment and conditional
            # or nested definitions where the value is harder to establish.
            if len(stores) != 1:
                return False
            parents: dict[ast.AST, ast.AST] = {}
            for parent in ast.walk(fn):
                for child in ast.iter_child_nodes(parent):
                    parents[child] = parent
            top: ast.AST = stores[0]
            while top in parents and parents[top] is not fn:
                top = parents[top]
            if (
                top not in fn.body
                or not isinstance(top, ast.Assign)
                or fn.body.index(top) >= fn.body.index(loop)
            ):
                return False
    if kind == "price":
        # The Python fallback relies on true builtins. Reject local or module
        # shadowing instead of trying to model arbitrary type()/str/int calls.
        bound = _bound_names(tree)
        if bound & {"type", "str", "int", "__builtins__"}:
            return False
        if any(
            isinstance(n, ast.Attribute)
            and n.attr in {"type", "str", "int"}
            and isinstance(n.ctx, (ast.Store, ast.Del))
            for n in ast.walk(tree)
        ):
            return False
        if any(
            isinstance(n, ast.Subscript)
            and isinstance(n.ctx, (ast.Store, ast.Del))
            and isinstance(n.value, ast.Name)
            and n.value.id == "__builtins__"
            and isinstance(n.slice, ast.Constant)
            and n.slice.value in {"type", "str", "int"}
            for n in ast.walk(tree)
        ):
            return False
        if any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in {"eval", "exec", "globals", "locals", "vars", "setattr", "delattr"}
            for n in ast.walk(tree)
        ):
            return False
    return True


def _match_loop(loop: ast.For) -> tuple[str, str, ast.expr, set[str]] | None:
    """Return (kind, accumulator, arg, loop bindings) for supported loops."""
    if loop.orelse or not isinstance(loop.iter, ast.Name):
        return None
    iterable = loop.iter.id if isinstance(loop.iter, ast.Name) else None
    if iterable is None:
        return None
    if len(loop.body) == 1 and isinstance(loop.body[0], ast.AugAssign):
        aug = loop.body[0]
        if (
            isinstance(aug.op, ast.Add)
            and isinstance(aug.target, ast.Name)
            and isinstance(loop.target, ast.Name)
        ):
            if _name(aug.value, loop.target.id):
                return "sum", aug.target.id, ast.Constant(None), {loop.target.id}
    # weighted: total += x*y, for x,y in rows
    if (
        len(loop.body) == 1
        and isinstance(loop.body[0], ast.AugAssign)
        and isinstance(loop.body[0].op, ast.Add)
        and isinstance(loop.body[0].target, ast.Name)
        and isinstance(loop.target, ast.Tuple)
        and len(loop.target.elts) == 2
        and all(isinstance(x, ast.Name) for x in loop.target.elts)
    ):
        x, y = (e.id for e in loop.target.elts)
        value = loop.body[0].value
        if (
            isinstance(value, ast.BinOp)
            and isinstance(value.op, ast.Mult)
            and _name(value.left, x)
            and _name(value.right, y)
        ):
            return "weighted", loop.body[0].target.id, ast.Constant(None), {x, y}
    # count: total=0; for x in rows: if x > threshold: total += 1
    if (
        len(loop.body) == 1
        and isinstance(loop.body[0], ast.If)
        and not loop.body[0].orelse
        and isinstance(loop.body[0].test, ast.Compare)
        and len(loop.body[0].test.ops) == 1
        and isinstance(loop.body[0].test.ops[0], ast.Gt)
        and len(loop.body[0].test.comparators) == 1
        and isinstance(loop.target, ast.Name)
        and len(loop.body[0].body) == 1
    ):
        cond = loop.body[0]
        bump = cond.body[0]
        if (
            isinstance(bump, ast.AugAssign)
            and isinstance(bump.op, ast.Add)
            and isinstance(bump.target, ast.Name)
            and isinstance(bump.value, ast.Constant)
            and type(bump.value.value) is int
            and bump.value.value == 1
            and _name(cond.test.left, loop.target.id)
            and isinstance(cond.test.comparators[0], ast.Name)
        ):
            return (
                "count",
                bump.target.id,
                ast.Name(id=cond.test.comparators[0].id, ctx=ast.Load()),
                {loop.target.id},
            )
    # valid: for x in rows: if not 0 <= x <= limit: return False; then True
    if (
        isinstance(loop.target, ast.Name)
        and len(loop.body) == 1
        and isinstance(loop.body[0], ast.If)
        and not loop.body[0].orelse
    ):
        cond = loop.body[0]
        if (
            isinstance(cond.test, ast.UnaryOp)
            and isinstance(cond.test.op, ast.Not)
            and isinstance(cond.test.operand, ast.Compare)
            and len(cond.test.operand.ops) == 2
            and all(isinstance(op, ast.LtE) for op in cond.test.operand.ops)
            and len(cond.test.operand.comparators) == 2
            and isinstance(cond.test.operand.left, ast.Constant)
            and type(cond.test.operand.left.value) is int
            and cond.test.operand.left.value == 0
            and _name(cond.test.operand.comparators[0], loop.target.id)
            and isinstance(cond.test.operand.comparators[1], ast.Name)
            and len(cond.body) == 1
            and isinstance(cond.body[0], ast.Return)
            and isinstance(cond.body[0].value, ast.Constant)
            and cond.body[0].value.value is False
        ):
            return (
                "valid",
                "",
                ast.Name(id=cond.test.operand.comparators[1].id, ctx=ast.Load()),
                {loop.target.id},
            )
    return None


def _pricing(loop: ast.For) -> tuple[ast.expr, set[str]] | None:
    # Exact form from the requested pricing site.  Matching full AST shapes
    # avoids accidentally rewriting similar application logic.
    if (
        not isinstance(loop.iter, ast.Name)
        or not isinstance(loop.target, ast.Tuple)
        or len(loop.target.elts) != 3
        or not all(isinstance(x, ast.Name) for x in loop.target.elts[:2])
        or len(loop.body) != 6
    ):
        return None
    if not all(isinstance(e, ast.Name) for e in loop.target.elts[:2]):
        return None
    item_name = loop.target.elts[1].id
    xyz = loop.target.elts[2]
    if (
        not isinstance(xyz, ast.Tuple)
        or len(xyz.elts) != 3
        or not all(isinstance(e, ast.Name) for e in xyz.elts)
    ):
        return None
    x, y, z = (e.id for e in xyz.elts)
    target_names = [loop.target.elts[0].id, item_name, x, y, z]
    if len(set(target_names)) != len(target_names):
        return None
    a0, a1, a2, add_x, add_y, add_z = loop.body
    if not (
        isinstance(a0, ast.If)
        and not a0.orelse
        and len(a0.body) == 1
        and isinstance(a0.body[0], ast.Return)
        and isinstance(a0.body[0].value, ast.Constant)
        and a0.body[0].value.value is None
    ):
        return None
    # type(name) is not str or name != model
    tests = a0.test
    if not (isinstance(tests, ast.BoolOp) and isinstance(tests.op, ast.Or) and len(tests.values) == 2):
        return None
    t0, t1 = tests.values
    if not (
        isinstance(t0, ast.Compare)
        and isinstance(t0.left, ast.Call)
        and _name(t0.left.func, "type")
        and len(t0.left.args) == 1
        and _name(t0.left.args[0], item_name)
        and len(t0.ops) == 1
        and isinstance(t0.ops[0], ast.IsNot)
        and _name(t0.comparators[0], "str")
        and isinstance(t1, ast.Compare)
        and _name(t1.left, item_name)
        and len(t1.ops) == 1
        and isinstance(t1.ops[0], ast.NotEq)
        and isinstance(t1.comparators[0], ast.Name)
    ):
        return None
    model = t1.comparators[0]
    if not (
        isinstance(a1, ast.If)
        and not a1.orelse
        and len(a1.body) == 1
        and isinstance(a1.body[0], ast.Return)
        and isinstance(a1.body[0].value, ast.Constant)
        and a1.body[0].value.value is None
        and isinstance(a1.test, ast.BoolOp)
        and isinstance(a1.test.op, ast.Or)
        and len(a1.test.values) == 3
    ):
        return None
    for test, var in zip(a1.test.values, (x, y, z)):
        if not (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Call)
            and _name(test.left.func, "type")
            and len(test.left.args) == 1
            and _name(test.left.args[0], var)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.IsNot)
            and _name(test.comparators[0], "int")
        ):
            return None
    if not (
        isinstance(a2, ast.If)
        and not a2.orelse
        and len(a2.body) == 1
        and isinstance(a2.body[0], ast.Return)
        and isinstance(a2.body[0].value, ast.Constant)
        and a2.body[0].value.value is None
    ):
        return None
    # Runtime guard performs the exact <= 10M checks; require all three names
    # to occur in the two range-check statements.
    if not isinstance(a2.test, ast.UnaryOp) or not isinstance(a2.test.op, ast.Not):
        return None
    ranges = a2.test.operand
    if not (isinstance(ranges, ast.BoolOp) and isinstance(ranges.op, ast.And) and len(ranges.values) == 3):
        return None
    for test, var in zip(ranges.values, (x, y, z)):
        if not (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Constant)
            and type(test.left.value) is int
            and test.left.value == 0
            and len(test.ops) == 2
            and all(isinstance(op, ast.LtE) for op in test.ops)
            and len(test.comparators) == 2
            and _name(test.comparators[0], var)
            and isinstance(test.comparators[1], ast.Constant)
            and type(test.comparators[1].value) is int
            and test.comparators[1].value == 10_000_000
        ):
            return None
    if not set((x, y, z)).issubset(_read_names(a2)):
        return None
    # The caller's preceding statement must be sx = sy = sz = 0 and the loop
    # must finish with exactly the three additions in order.
    additions = (add_x, add_y, add_z)
    if any(
        not isinstance(s, ast.AugAssign)
        or not isinstance(s.op, ast.Add)
        or not isinstance(s.target, ast.Name)
        or not _name(s.value, val)
        for s, val in zip(additions, (x, y, z))
    ):
        return None
    accumulators = tuple(s.target.id for s in additions)
    if len(set(accumulators)) != 3:
        return None
    return model, set(target_names)


def transform(source: str, filename: str) -> tuple[str, list[dict]]:
    """Add guarded dispatch branches for recognized loops.

    Each metadata record identifies the specialization, source line, and
    injected helper call. Unsupported or ambiguous source is returned intact.
    """
    try:
        tree = ast.parse(source, filename=filename)
    except (SyntaxError, ValueError):
        return source, []
    fresh = _fresh(source, filename)
    generated_names: set[str] = set()
    changed = False
    metadata: list[dict] = []

    def process_body(body: list[ast.stmt]) -> list[ast.stmt]:
        nonlocal changed, fresh
        out: list[ast.stmt] = []
        i = 0
        while i < len(body):
            stmt = body[i]
            # Recursively process nested blocks without changing their lexical scope.
            for field, value in ast.iter_fields(stmt):
                if isinstance(value, list) and value and all(isinstance(x, ast.stmt) for x in value):
                    setattr(stmt, field, process_body(value))
            matched = None
            prelude: list[ast.stmt] = []
            if isinstance(stmt, ast.For):
                matched = _match_loop(stmt)
                if matched:
                    kind, accumulator, arg, bindings = matched
                    if kind == "valid":
                        next_stmt = body[i + 1] if i + 1 < len(body) else None
                        if not (
                            isinstance(next_stmt, ast.Return)
                            and isinstance(next_stmt.value, ast.Constant)
                            and next_stmt.value.value is True
                        ):
                            matched = None
                    if kind in {"sum", "weighted", "count"}:
                        if i > 0 and _assigns_name(body[i - 1], accumulator):
                            init = body[i - 1]
                            repeated = i > 1 and _assigns_name(body[i - 2], accumulator)
                            if (
                                not repeated
                                and isinstance(init.value, ast.Constant)
                                and type(init.value.value) is int
                                and init.value.value == 0
                            ):
                                prelude = [init]
                            else:
                                matched = None
                        else:
                            matched = None
                    if matched:
                        fn = _function_for(tree, stmt)
                        params = (
                            {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}
                            if fn is not None
                            else set()
                        )
                        if (
                            accumulator in bindings
                            or accumulator in params
                            or not _safe_scope(tree, stmt, bindings)
                            or not _safe_arguments(tree, stmt, stmt.iter.id, arg, kind)
                        ):
                            matched = None
                else:
                    pricing = _pricing(stmt)
                    if pricing and i > 0:
                        init = body[i - 1]
                        pricing_accs = (
                            tuple(s.target.id for s in stmt.body[3:])
                            if all(
                                isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name)
                                for s in stmt.body[3:]
                            )
                            else ()
                        )
                        if (
                            isinstance(init, ast.Assign)
                            and len(init.targets) == 3
                            and all(isinstance(e, ast.Name) for e in init.targets)
                            and tuple(e.id for e in init.targets) == pricing_accs
                            and isinstance(init.value, ast.Constant)
                            and type(init.value.value) is int
                            and init.value.value == 0
                            and isinstance(pricing[0], ast.Name)
                        ):
                            repeated = False
                            if i > 1:
                                prior = body[i - 2]
                                repeated = (
                                    isinstance(prior, ast.Assign)
                                    and len(prior.targets) == 3
                                    and all(isinstance(e, ast.Name) for e in prior.targets)
                                    and tuple(e.id for e in prior.targets) == pricing_accs
                                )
                            if repeated:
                                out.append(stmt)
                                i += 1
                                continue
                            prelude = [init]
                            matched = ("price", "", pricing[0], pricing[1])
                            if not _safe_scope(tree, stmt, pricing[1]) or not _safe_arguments(
                                tree, stmt, stmt.iter.id, pricing[0], "price"
                            ):
                                matched = None
                            fn = _function_for(tree, stmt)
                            params = (
                                {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}
                                if fn is not None
                                else set()
                            )
                            if set(pricing_accs) & set(pricing[1]) or set(pricing_accs) & params:
                                matched = None
                if matched:
                    kind, accumulator, arg, bindings = matched
                    rows = stmt.iter
                    temp = fresh
                    generated_names.add(temp)
                    fresh = _fresh(source + "\n" + "\n".join(generated_names), filename)
                    call = ast.Call(
                        func=ast.Name(id="__nytro_try_loop", ctx=ast.Load()),
                        args=[ast.Constant(kind), copy.deepcopy(rows), copy.deepcopy(arg)],
                        keywords=[],
                    )
                    assign_result = ast.Assign(targets=[ast.Name(id=temp, ctx=ast.Store())], value=call)
                    miss_test = ast.Compare(
                        left=ast.Name(id=temp, ctx=ast.Load()),
                        ops=[ast.Is()],
                        comparators=[ast.Constant(None)],
                    )
                    original = prelude + [copy.deepcopy(stmt)]
                    if kind == "valid":
                        # A successful helper result is True/False; preserve the
                        # original early return whenever guards decline the input.
                        fast = [ast.Return(value=ast.Name(id=temp, ctx=ast.Load()))]
                    elif kind == "price":
                        # Price helper returns the three accumulator totals.
                        accs = [s.target.id for s in stmt.body[3:]]
                        fast = [
                            ast.Assign(
                                targets=[
                                    ast.Tuple(
                                        elts=[ast.Name(id=n, ctx=ast.Store()) for n in accs],
                                        ctx=ast.Store(),
                                    )
                                ],
                                value=ast.Name(id=temp, ctx=ast.Load()),
                            )
                        ]
                    elif kind == "weighted":
                        iterator_name = fresh
                        generated_names.add(iterator_name)
                        fresh = _fresh(source + "\n" + "\n".join(generated_names), filename)
                        full_test = ast.Compare(
                            left=ast.Attribute(
                                value=ast.Name(id=temp, ctx=ast.Load()),
                                attr="__class__",
                                ctx=ast.Load(),
                            ),
                            ops=[ast.Is()],
                            comparators=[
                                ast.Attribute(
                                    value=ast.Constant(value=0),
                                    attr="__class__",
                                    ctx=ast.Load(),
                                )
                            ],
                        )
                        full = ast.Assign(
                            targets=[ast.Name(id=accumulator, ctx=ast.Store())],
                            value=ast.Name(id=temp, ctx=ast.Load()),
                        )
                        resumed = ast.Assign(
                            targets=[
                                ast.Tuple(
                                    elts=[
                                        ast.Name(id=accumulator, ctx=ast.Store()),
                                        ast.Name(id=iterator_name, ctx=ast.Store()),
                                    ],
                                    ctx=ast.Store(),
                                )
                            ],
                            value=ast.Name(id=temp, ctx=ast.Load()),
                        )
                        resume_loop = copy.deepcopy(stmt)
                        resume_loop.iter = ast.Name(id=iterator_name, ctx=ast.Load())
                        fast = [ast.If(test=full_test, body=[full], orelse=[resumed, resume_loop])]
                    else:
                        fast = [
                            ast.Assign(
                                targets=[ast.Name(id=accumulator, ctx=ast.Store())],
                                value=ast.Name(id=temp, ctx=ast.Load()),
                            )
                        ]
                    branch = ast.If(test=miss_test, body=original, orelse=fast)
                    out.extend([assign_result, branch])
                    metadata.append(
                        {
                            "kind": kind,
                            "line": stmt.lineno,
                            "filename": filename,
                            "helper": "__nytro_try_loop",
                            "miss_fallback": True,
                        }
                    )
                    changed = True
                    i += 1
                    continue
            out.append(stmt)
            i += 1
        return out

    tree.body = process_body(tree.body)
    if not changed:
        return source, []
    ast.fix_missing_locations(tree)
    try:
        return ast.unparse(tree) + "\n", metadata
    except (ValueError, TypeError):
        return source, []
