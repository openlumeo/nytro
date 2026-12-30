"""Independent semantic audit for optimizer source rewrites."""

from __future__ import annotations

import ast
from typing import Any


_KINDS = {"sum", "weighted", "count", "valid", "price"}


def _fail(message: str) -> None:
    raise ValueError(f"optimizer rewrite audit failed: {message}")


def _same(left: ast.AST, right: ast.AST) -> bool:
    return ast.dump(left, include_attributes=False) == ast.dump(right, include_attributes=False)


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _same_expr(left: ast.AST, right: ast.AST) -> bool:
    if isinstance(left, ast.Name) and isinstance(right, ast.Name):
        return left.id == right.id
    return _same(left, right)


def _is_zero_assign(stmt: ast.stmt, target: str) -> bool:
    return (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and _is_name(stmt.targets[0], target)
        and isinstance(stmt.value, ast.Constant)
        and type(stmt.value.value) is int
        and stmt.value.value == 0
    )


def _one_compare(node: ast.AST, op: type[ast.cmpop], left: ast.expr, right: ast.expr) -> bool:
    return (
        isinstance(node, ast.Compare)
        and _same_expr(node.left, left)
        and len(node.ops) == 1
        and type(node.ops[0]) is op
        and len(node.comparators) == 1
        and _same_expr(node.comparators[0], right)
    )


def _return_const(stmt: ast.stmt, value: Any) -> bool:
    return (
        isinstance(stmt, ast.Return)
        and isinstance(stmt.value, ast.Constant)
        and type(stmt.value.value) is type(value)
        and stmt.value.value == value
    )


def _audit_price(
    loop: ast.For, rows: ast.expr, model: ast.expr, accumulators: tuple[str, str, str]
) -> bool:
    if not (
        isinstance(loop.iter, ast.Name)
        and _same(loop.iter, rows)
        and isinstance(loop.target, ast.Tuple)
        and len(loop.target.elts) == 3
        and len(loop.body) == 6
        and not loop.orelse
    ):
        return False
    if not all(isinstance(x, ast.Name) for x in loop.target.elts[:2]):
        return False
    item = loop.target.elts[1]
    values = loop.target.elts[2]
    if (
        not isinstance(values, ast.Tuple)
        or len(values.elts) != 3
        or not all(isinstance(x, ast.Name) for x in values.elts)
    ):
        return False
    x, y, z = values.elts
    first, second, third, *adds = loop.body
    if not (
        isinstance(first, ast.If)
        and not first.orelse
        and len(first.body) == 1
        and _return_const(first.body[0], None)
        and isinstance(first.test, ast.BoolOp)
        and isinstance(first.test.op, ast.Or)
        and len(first.test.values) == 2
    ):
        return False
    t0, t1 = first.test.values
    if not (
        isinstance(t0, ast.Compare)
        and isinstance(t0.left, ast.Call)
        and _is_name(t0.left.func, "type")
        and len(t0.left.args) == 1
        and _same_expr(t0.left.args[0], item)
        and len(t0.ops) == 1
        and type(t0.ops[0]) is ast.IsNot
        and len(t0.comparators) == 1
        and _is_name(t0.comparators[0], "str")
        and _one_compare(t1, ast.NotEq, item, model)
    ):
        return False
    if not (
        isinstance(second, ast.If)
        and not second.orelse
        and len(second.body) == 1
        and _return_const(second.body[0], None)
        and isinstance(second.test, ast.BoolOp)
        and isinstance(second.test.op, ast.Or)
        and len(second.test.values) == 3
    ):
        return False
    for test, value in zip(second.test.values, (x, y, z)):
        if not (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Call)
            and _is_name(test.left.func, "type")
            and len(test.left.args) == 1
            and _same_expr(test.left.args[0], value)
            and len(test.ops) == 1
            and type(test.ops[0]) is ast.IsNot
            and len(test.comparators) == 1
            and _is_name(test.comparators[0], "int")
        ):
            return False
    if not (
        isinstance(third, ast.If)
        and not third.orelse
        and len(third.body) == 1
        and _return_const(third.body[0], None)
        and isinstance(third.test, ast.UnaryOp)
        and isinstance(third.test.op, ast.Not)
        and isinstance(third.test.operand, ast.BoolOp)
        and isinstance(third.test.operand.op, ast.And)
        and len(third.test.operand.values) == 3
    ):
        return False
    for test, value in zip(third.test.operand.values, (x, y, z)):
        if not (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Constant)
            and type(test.left.value) is int
            and test.left.value == 0
            and len(test.ops) == 2
            and all(type(op) is ast.LtE for op in test.ops)
            and len(test.comparators) == 2
            and _same_expr(test.comparators[0], value)
            and isinstance(test.comparators[1], ast.Constant)
            and type(test.comparators[1].value) is int
            and test.comparators[1].value == 10_000_000
        ):
            return False
    return all(
        isinstance(stmt, ast.AugAssign)
        and isinstance(stmt.op, ast.Add)
        and _is_name(stmt.target, acc)
        and _same_expr(stmt.value, value)
        for stmt, acc, value in zip(adds, accumulators, (x, y, z))
    )


def _audit_weighted_resume(fast: list[ast.stmt], total: str, temp: str, original_loop: ast.For) -> None:
    if len(fast) != 1 or not isinstance(fast[0], ast.If):
        _fail("weighted fast path must distinguish full result from resume tuple")
    branch = fast[0]
    if not (
        isinstance(branch.test, ast.Compare)
        and isinstance(branch.test.left, ast.Attribute)
        and branch.test.left.attr == "__class__"
        and _is_name(branch.test.left.value, temp)
        and len(branch.test.ops) == 1
        and type(branch.test.ops[0]) is ast.Is
        and len(branch.test.comparators) == 1
        and isinstance(branch.test.comparators[0], ast.Attribute)
        and branch.test.comparators[0].attr == "__class__"
        and isinstance(branch.test.comparators[0].value, ast.Constant)
        and type(branch.test.comparators[0].value.value) is int
        and branch.test.comparators[0].value.value == 0
        and len(branch.body) == 1
    ):
        _fail("weighted full-result discriminator changed")
    full = branch.body[0]
    if not (
        isinstance(full, ast.Assign)
        and len(full.targets) == 1
        and _is_name(full.targets[0], total)
        and _is_name(full.value, temp)
    ):
        _fail("weighted full result must assign the accumulator")
    if len(branch.orelse) != 2 or not isinstance(branch.orelse[0], ast.Assign):
        _fail("weighted resume path must unpack prefix and iterator")
    unpack, resume_loop = branch.orelse
    if not (
        len(unpack.targets) == 1
        and isinstance(unpack.targets[0], ast.Tuple)
        and len(unpack.targets[0].elts) == 2
        and _is_name(unpack.targets[0].elts[0], total)
        and isinstance(unpack.targets[0].elts[1], ast.Name)
        and _is_name(unpack.value, temp)
        and isinstance(resume_loop, ast.For)
    ):
        _fail("weighted resume prefix or iterator mapping changed")
    iterator = unpack.targets[0].elts[1].id
    if iterator == total or iterator in {
        n.id for n in ast.walk(original_loop.target) if isinstance(n, ast.Name)
    }:
        _fail("weighted resume iterator aliases an accumulator or row binding")
    if not (
        _is_name(resume_loop.iter, iterator)
        and _same(resume_loop.target, original_loop.target)
        and not resume_loop.orelse
        and len(resume_loop.body) == len(original_loop.body) == 1
        and _same(resume_loop.body[0], original_loop.body[0])
    ):
        _fail("weighted resume loop must preserve the original arithmetic over the iterator")


def _audit_fallback(
    kind: str, rows: ast.expr, arg: ast.expr, fallback: list[ast.stmt], fast: list[ast.stmt], temp: str
) -> tuple[list[ast.stmt], str | None]:
    """Validate the helper mapping and return original statements plus duplicated-init target."""
    if kind in {"sum", "weighted", "count", "price"}:
        if len(fallback) != 2 or not isinstance(fallback[1], ast.For):
            _fail(f"{kind} fallback must contain its zero initializer and loop")
        loop = fallback[1]
        if not isinstance(loop.iter, ast.Name) or not _same(loop.iter, rows):
            _fail(f"{kind} rows mapping changed")
        if kind == "sum":
            if (
                not isinstance(loop.target, ast.Name)
                or len(loop.body) != 1
                or not _is_zero_assign(
                    fallback[0],
                    loop.body[0].target.id
                    if isinstance(loop.body[0], ast.AugAssign) and isinstance(loop.body[0].target, ast.Name)
                    else "",
                )
            ):
                _fail("sum accumulator initializer or target changed")
            total = loop.body[0].target.id
            if (
                not isinstance(loop.body[0], ast.AugAssign)
                or not isinstance(loop.body[0].op, ast.Add)
                or not _same_expr(loop.body[0].value, loop.target)
            ):
                _fail("sum operand mapping changed")
            if not (isinstance(arg, ast.Constant) and arg.value is None):
                _fail("sum helper must not receive an operand")
        elif kind == "weighted":
            if (
                not isinstance(loop.target, ast.Tuple)
                or len(loop.target.elts) != 2
                or not all(isinstance(x, ast.Name) for x in loop.target.elts)
                or len(loop.body) != 1
            ):
                _fail("weighted row binding changed")
            aug = loop.body[0]
            total = (
                aug.target.id if isinstance(aug, ast.AugAssign) and isinstance(aug.target, ast.Name) else ""
            )
            if (
                not _is_zero_assign(fallback[0], total)
                or not isinstance(aug, ast.AugAssign)
                or not isinstance(aug.op, ast.Add)
            ):
                _fail("weighted accumulator changed")
            x, y = loop.target.elts
            if not (
                isinstance(aug.value, ast.BinOp)
                and isinstance(aug.value.op, ast.Mult)
                and _same_expr(aug.value.left, x)
                and _same_expr(aug.value.right, y)
            ):
                _fail("weighted operands changed or reordered")
            if not (isinstance(arg, ast.Constant) and arg.value is None):
                _fail("weighted helper must not receive an operand")
        elif kind == "count":
            if (
                not isinstance(loop.target, ast.Name)
                or len(loop.body) != 1
                or not isinstance(loop.body[0], ast.If)
            ):
                _fail("count row binding or branch changed")
            branch = loop.body[0]
            if (
                not isinstance(branch.test, ast.Compare)
                or not _same_expr(branch.test.left, loop.target)
                or len(branch.test.ops) != 1
                or type(branch.test.ops[0]) is not ast.Gt
                or len(branch.test.comparators) != 1
                or not _same_expr(branch.test.comparators[0], arg)
            ):
                _fail("count threshold mapping changed")
            if len(branch.body) != 1 or not isinstance(branch.body[0], ast.AugAssign):
                _fail("count increment branch changed")
            aug = branch.body[0]
            total = aug.target.id if isinstance(aug.target, ast.Name) else ""
            if (
                not _is_zero_assign(fallback[0], total)
                or not isinstance(aug.op, ast.Add)
                or not isinstance(aug.value, ast.Constant)
                or type(aug.value.value) is not int
                or aug.value.value != 1
            ):
                _fail("count accumulator or increment changed")
        else:
            if (
                not isinstance(arg, (ast.Name, ast.Constant))
                or not isinstance(fallback[0], ast.Assign)
                or len(fallback[0].targets) != 3
                or not all(isinstance(t, ast.Name) for t in fallback[0].targets)
            ):
                _fail("price model or accumulator initializer changed")
            accs = tuple(t.id for t in fallback[0].targets)
            if not isinstance(arg, ast.Name) or not _audit_price(loop, rows, arg, accs):
                _fail("price model, row operands, guards, or totals changed")
            total = ""
        if kind == "weighted":
            _audit_weighted_resume(fast, total, temp, loop)
        elif kind != "price" and (
            not isinstance(fast, list)
            or len(fast) != 1
            or not isinstance(fast[0], ast.Assign)
            or len(fast[0].targets) != 1
            or not _is_name(fast[0].targets[0], total)
            or not _is_name(fast[0].value, temp)
        ):
            _fail(f"{kind} fast result target changed")
        if kind == "price":
            if not (
                len(fast) == 1
                and isinstance(fast[0], ast.Assign)
                and len(fast[0].targets) == 1
                and isinstance(fast[0].targets[0], ast.Tuple)
                and len(fast[0].targets[0].elts) == 3
                and all(_is_name(t, a) for t, a in zip(fast[0].targets[0].elts, accs))
                and _is_name(fast[0].value, temp)
            ):
                _fail("price fast totals mapping changed")
        return [fallback[1]], None if kind == "price" else total

    if kind == "valid":
        if not (
            isinstance(rows, ast.Name)
            and isinstance(arg, ast.Name)
            and len(fallback) == 1
            and isinstance(fallback[0], ast.For)
            and not fallback[0].orelse
            and isinstance(fallback[0].target, ast.Name)
            and isinstance(fast, list)
            and len(fast) == 1
            and isinstance(fast[0], ast.Return)
            and _is_name(fast[0].value, temp)
        ):
            _fail("valid loop or return mapping changed")
        loop = fallback[0]
        if not (
            isinstance(loop.iter, ast.Name)
            and _same(loop.iter, rows)
            and len(loop.body) == 1
            and isinstance(loop.body[0], ast.If)
            and not loop.body[0].orelse
        ):
            _fail("valid row loop changed")
        cond = loop.body[0]
        if not (
            isinstance(cond.test, ast.UnaryOp)
            and isinstance(cond.test.op, ast.Not)
            and isinstance(cond.test.operand, ast.Compare)
            and len(cond.test.operand.ops) == 2
            and all(type(op) is ast.LtE for op in cond.test.operand.ops)
            and isinstance(cond.test.operand.left, ast.Constant)
            and type(cond.test.operand.left.value) is int
            and cond.test.operand.left.value == 0
            and len(cond.test.operand.comparators) == 2
            and _same_expr(cond.test.operand.comparators[0], loop.target)
            and _same_expr(cond.test.operand.comparators[1], arg)
            and len(cond.body) == 1
            and _return_const(cond.body[0], False)
        ):
            _fail("valid guard or early-false return changed")
        return fallback, None
    _fail(f"unsupported specialization {kind!r}")
    raise AssertionError("unreachable")


def check_rewrite(original: str, transformed: str, metadata: list[dict]) -> None:
    """Reject any rewrite whose helper branch is not an exact supported specialization.

    The audit validates helper kind, input rows/operand, fallback loop, fast result
    targets and exact early-return behavior, then reconstructs and compares the
    transformed module with the original AST.
    """
    try:
        before = ast.parse(original)
        after = ast.parse(transformed)
    except (SyntaxError, ValueError) as exc:
        _fail(f"source does not parse: {exc}")
    if not isinstance(metadata, list) or any(not isinstance(m, dict) for m in metadata):
        _fail("metadata must be a list of records")
    expected = []
    for item in metadata:
        kind = item.get("kind")
        if (
            kind not in _KINDS
            or item.get("helper") != "__nytro_try_loop"
            or item.get("miss_fallback") is not True
        ):
            _fail("metadata contains an unsupported helper record")
        if (
            type(item.get("line")) is not int
            or item["line"] < 1
            or not isinstance(item.get("filename"), str)
        ):
            _fail("metadata location is malformed")
        expected.append(kind)
    found: list[str] = []

    def rewrite_lists(node: ast.AST) -> None:
        for field, value in ast.iter_fields(node):
            if isinstance(value, list) and (not value or all(isinstance(x, ast.stmt) for x in value)):
                out: list[ast.stmt] = []
                i = 0
                while i < len(value):
                    stmt = value[i]
                    if (
                        isinstance(stmt, ast.Assign)
                        and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                        and isinstance(stmt.value, ast.Call)
                        and _is_name(stmt.value.func, "__nytro_try_loop")
                    ):
                        temp = stmt.targets[0].id
                        call = stmt.value
                        if (
                            len(call.args) != 3
                            or call.keywords
                            or not isinstance(call.args[0], ast.Constant)
                            or call.args[0].value not in _KINDS
                        ):
                            _fail("helper call signature changed")
                        kind = call.args[0].value
                        if i + 1 >= len(value) or not isinstance(value[i + 1], ast.If):
                            _fail("helper call has no guarded fallback branch")
                        branch = value[i + 1]
                        if not (
                            isinstance(branch.test, ast.Compare)
                            and _is_name(branch.test.left, temp)
                            and len(branch.test.ops) == 1
                            and type(branch.test.ops[0]) is ast.Is
                            and len(branch.test.comparators) == 1
                            and isinstance(branch.test.comparators[0], ast.Constant)
                            and branch.test.comparators[0].value is None
                        ):
                            _fail("fallback condition is not helper-result-is-None")
                        if len(found) >= len(expected) or expected[len(found)] != kind:
                            _fail("helper kind does not match metadata order")
                        found.append(kind)
                        fallback, fast = branch.body, branch.orelse
                        if not fallback:
                            _fail("empty original fallback")
                        rows, arg = call.args[1], call.args[2]
                        replacement, duplicated_init = _audit_fallback(
                            kind, rows, arg, fallback, fast, temp
                        )
                        if duplicated_init and out and _same(out[-1], fallback[0]):
                            out.extend(replacement)
                        else:
                            out.extend(fallback if kind == "valid" else replacement)
                        i += 2
                        continue
                    if (
                        isinstance(stmt, ast.Expr)
                        and isinstance(stmt.value, ast.Call)
                        and _is_name(stmt.value.func, "__nytro_try_loop")
                    ):
                        _fail("unpaired helper call")
                    # Recursively audit nested suites before retaining the statement.
                    rewrite_lists(stmt)
                    out.append(stmt)
                    i += 1
                setattr(node, field, out)
            elif isinstance(value, ast.AST):
                rewrite_lists(value)

    rewrite_lists(after)
    if found != expected:
        _fail("metadata count or helper order mismatch")
    if not _same(before, after):
        _fail("transformed module changes operations outside audited templates")
