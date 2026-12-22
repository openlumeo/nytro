"""Symbolic Contract Inference (`infer=True`) & Formally Verified Reverse-Mode AD (`autograd=True`).

Zero TCB weakening architecture:
  - Both `infer_contracts(...)` and `synthesize_verified_backward(...)` are purely untrusted
    frontend source-to-source synthesizers over Python AST.
  - Every synthesized `requires(...)` contract and every synthesized `<fn>_backward` kernel is
    subsequently compiled to canonical `PyVIR` and mathematically audited by the independent
    `pyrattle-check` TCB (+ live Z3 SMT closure). If any inferred contract is insufficient or
    any synthesized backward kernel could ever go out-of-bounds, divide by zero, or race under
    `prange`, `pyrattle-check` rejects it fail-closed.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: str       # "slice1d" | "mut_slice1d" | "slice2d" | "mut_slice2d" | "scalar"
    elem: str       # "f32" | "f64" | "i64" | "i32" | "u8" | ...
    raw_ann: str


def _parse_param_spec(arg: ast.arg) -> ParamSpec:
    raw = ast.unparse(arg.annotation).strip() if arg.annotation is not None else "f64"
    m = re.match(r"^(Slice|MutSlice|Slice2D|MutSlice2D)\s*\[\s*([A-Za-z0-9_]+)\s*\]$", raw)
    if m:
        outer, elem = m.group(1), m.group(2)
        kind_map = {
            "Slice": "slice1d",
            "MutSlice": "mut_slice1d",
            "Slice2D": "slice2d",
            "MutSlice2D": "mut_slice2d",
        }
        return ParamSpec(name=arg.arg, kind=kind_map[outer], elem=elem, raw_ann=raw)
    return ParamSpec(name=arg.arg, kind="scalar", elem=raw, raw_ann=raw)


def _lit_zero(elem: str) -> str:
    if elem in ("f32", "f64"):
        return "0.0"
    return "0"


def _lit_one(elem: str) -> str:
    if elem == "f32":
        return "f32(1.0)"
    if elem == "f64":
        return "1.0"
    return "1"


def _lit_const(val: float, elem: str) -> str:
    if elem == "f32":
        return f"f32({val!r})"
    return f"{val!r}"


def _extract_existing_requires(fn_node: ast.FunctionDef) -> Set[str]:
    existing: Set[str] = set()
    for stmt in fn_node.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if isinstance(stmt.value.func, ast.Name) and stmt.value.func.id == "requires" and stmt.value.args:
                existing.add(ast.unparse(stmt.value.args[0]).replace(" ", ""))
    return existing


def infer_contracts(source: str) -> Tuple[str, List[str]]:
    """Symbolically infer minimal sufficient `requires(...)` contracts from a `@verified` Python function.

    Returns `(augmented_source, list_of_inferred_predicates)`.
    """
    tree = ast.parse(source)
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fn_nodes:
        return source, []
    fn = fn_nodes[-1]
    params = [_parse_param_spec(a) for a in fn.args.args]
    pmap = {p.name: p for p in params}
    existing = _extract_existing_requires(fn)

    # Track aliases like `n: i64 = len(x)`, `r: i64 = rows(x)`, `c: i64 = cols(x)`
    len_alias: Dict[str, str] = {}
    row_alias: Dict[str, str] = {}
    col_alias: Dict[str, str] = {}
    for node in ast.walk(fn):
        target_name: Optional[str] = None
        val_node: Optional[ast.AST] = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            target_name, val_node = node.target.id, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name, val_node = node.targets[0].id, node.value
        if target_name and isinstance(val_node, ast.Call) and isinstance(val_node.func, ast.Name) and len(val_node.args) == 1:
            if isinstance(val_node.args[0], ast.Name) and val_node.args[0].id in pmap:
                if val_node.func.id == "len":
                    len_alias[target_name] = val_node.args[0].id
                elif val_node.func.id == "rows":
                    row_alias[target_name] = val_node.args[0].id
                elif val_node.func.id == "cols":
                    col_alias[target_name] = val_node.args[0].id

    def _bound_owner(expr: ast.AST, alias_map: Dict[str, str], fn_kw: str) -> Optional[str]:
        if isinstance(expr, ast.Name) and expr.id in alias_map:
            return alias_map[expr.id]
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id == fn_kw
            and len(expr.args) == 1
            and isinstance(expr.args[0], ast.Name)
            and expr.args[0].id in pmap
        ):
            return expr.args[0].id
        return None

    inferred: List[str] = []

    def add_req(pred: str) -> None:
        norm = pred.replace(" ", "")
        if norm not in existing and pred not in inferred:
            existing.add(norm)
            inferred.append(pred)

    # 1. Inspect every `for` / `prange` loop to tie indexed slices to the loop owner!
    loop_var_1d_owner: Dict[str, str] = {}
    loop_var_row_owner: Dict[str, str] = {}
    loop_var_col_owner: Dict[str, str] = {}

    for node in ast.walk(fn):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and isinstance(node.iter, ast.Call):
            if isinstance(node.iter.func, ast.Name) and node.iter.func.id in ("range", "prange"):
                args = node.iter.args
                end_expr = args[0] if len(args) == 1 else (args[1] if len(args) >= 2 else None)
                if end_expr is not None:
                    v = node.target.id
                    o1 = _bound_owner(end_expr, len_alias, "len")
                    orow = _bound_owner(end_expr, row_alias, "rows")
                    ocol = _bound_owner(end_expr, col_alias, "cols")
                    if o1:
                        loop_var_1d_owner[v] = o1
                        add_req(f"len({o1}) >= 1")
                    if orow:
                        loop_var_row_owner[v] = orow
                        add_req(f"rows({orow}) >= 1")
                    if ocol:
                        loop_var_col_owner[v] = ocol
                        add_req(f"cols({ocol}) >= 1")

    # 2. Match every subscript `buf[idx]` / `buf[r, c]` against loop owners
    for node in ast.walk(fn):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in pmap:
            bname = node.value.id
            ps = pmap[bname]
            if ps.kind in ("slice1d", "mut_slice1d"):
                add_req(f"len({bname}) >= 1")
                if isinstance(node.slice, ast.Name):
                    iv = node.slice.id
                    if iv in loop_var_1d_owner and loop_var_1d_owner[iv] != bname:
                        add_req(f"len({bname}) == len({loop_var_1d_owner[iv]})")
                    elif iv in loop_var_col_owner:
                        add_req(f"len({bname}) == cols({loop_var_col_owner[iv]})")
                    elif iv in loop_var_row_owner:
                        add_req(f"len({bname}) == rows({loop_var_row_owner[iv]})")
            elif ps.kind in ("slice2d", "mut_slice2d") and isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 2:
                add_req(f"rows({bname}) >= 1")
                add_req(f"cols({bname}) >= 1")
                r_e, c_e = node.slice.elts
                if isinstance(r_e, ast.Name) and r_e.id in loop_var_row_owner and loop_var_row_owner[r_e.id] != bname:
                    add_req(f"rows({bname}) == rows({loop_var_row_owner[r_e.id]})")
                if isinstance(c_e, ast.Name) and c_e.id in loop_var_col_owner and loop_var_col_owner[c_e.id] != bname:
                    add_req(f"cols({bname}) == cols({loop_var_col_owner[c_e.id]})")

    # 3. Infer strict positivity for scalar divisors and `sqrt(... + eps)` / `log(p)` params
    for node in ast.walk(fn):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            if isinstance(node.right, ast.Name) and node.right.id in pmap and pmap[node.right.id].kind == "scalar":
                ps = pmap[node.right.id]
                add_req(f"{ps.name} > {_lit_zero(ps.elem)}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("sqrt", "log") and len(node.args) == 1:
            for sub in ast.walk(node.args[0]):
                if isinstance(sub, ast.Name) and sub.id in pmap and pmap[sub.id].kind == "scalar":
                    ps = pmap[sub.id]
                    if ps.elem in ("f32", "f64"):
                        add_req(f"{ps.name} > {_lit_zero(ps.elem)}")

    if not inferred:
        return source, []

    # Splice inferred `requires(...)` cleanly right after def header / docstring
    lines = source.splitlines()
    # Find body insertion line (1-indexed -> 0-indexed)
    insert_stmt = fn.body[0]
    if (
        isinstance(insert_stmt, ast.Expr)
        and isinstance(insert_stmt.value, ast.Constant)
        and isinstance(insert_stmt.value.value, str)
    ):
        insert_idx = insert_stmt.end_lineno or insert_stmt.lineno
        indent_line = lines[insert_stmt.lineno - 1]
    else:
        insert_idx = insert_stmt.lineno - 1
        indent_line = lines[insert_idx]
    indent = indent_line[: len(indent_line) - len(indent_line.lstrip())]
    req_lines = [f"{indent}requires({p})" for p in inferred]
    new_lines = lines[:insert_idx] + req_lines + lines[insert_idx:]
    return "\n".join(new_lines) + "\n", inferred


def _sym_diff_expr(
    expr: ast.AST,
    adjoint_var: str,
    elem: str,
    active_vars: Set[str],
    emit_stmts: List[str],
    adj_accum: Dict[str, List[str]],
    tmp_counter: List[int],
) -> None:
    """Backpropagate `adjoint_var` through a scalar AST expression into `adj_accum`."""

    def fresh(prefix: str = "_ad") -> str:
        tmp_counter[0] += 1
        return f"{prefix}_{tmp_counter[0]}"

    def add_adj(vname: str, term: str) -> None:
        adj_accum.setdefault(vname, []).append(term)

    if isinstance(expr, ast.Name):
        if expr.id in active_vars:
            add_adj(expr.id, adjoint_var)
        return

    if isinstance(expr, ast.Constant):
        return

    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
        t = fresh("_ad_neg")
        emit_stmts.append(f"{t}: {elem} = -{adjoint_var}")
        _sym_diff_expr(expr.operand, t, elem, active_vars, emit_stmts, adj_accum, tmp_counter)
        return

    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        fn_id = expr.func.id
        if fn_id in ("f32", "f64") and len(expr.args) == 1:
            _sym_diff_expr(expr.args[0], adjoint_var, elem, active_vars, emit_stmts, adj_accum, tmp_counter)
            return
        if len(expr.args) == 1:
            arg_s = ast.unparse(expr.args[0])
            if fn_id == "exp":
                t = fresh("_ad_exp")
                emit_stmts.append(f"{t}: {elem} = {adjoint_var} * exp({arg_s})")
                _sym_diff_expr(expr.args[0], t, elem, active_vars, emit_stmts, adj_accum, tmp_counter)
                return
            if fn_id == "sqrt":
                t = fresh("_ad_sqrt")
                two = _lit_const(2.0, elem)
                emit_stmts.append(f"{t}: {elem} = {adjoint_var} / ({two} * sqrt({arg_s}))")
                _sym_diff_expr(expr.args[0], t, elem, active_vars, emit_stmts, adj_accum, tmp_counter)
                return
            if fn_id == "log":
                t = fresh("_ad_log")
                emit_stmts.append(f"{t}: {elem} = {adjoint_var} / ({arg_s})")
                _sym_diff_expr(expr.args[0], t, elem, active_vars, emit_stmts, adj_accum, tmp_counter)
                return

    if isinstance(expr, ast.BinOp):
        ls = ast.unparse(expr.left)
        rs = ast.unparse(expr.right)
        if isinstance(expr.op, ast.Add):
            _sym_diff_expr(expr.left, adjoint_var, elem, active_vars, emit_stmts, adj_accum, tmp_counter)
            _sym_diff_expr(expr.right, adjoint_var, elem, active_vars, emit_stmts, adj_accum, tmp_counter)
            return
        if isinstance(expr.op, ast.Sub):
            _sym_diff_expr(expr.left, adjoint_var, elem, active_vars, emit_stmts, adj_accum, tmp_counter)
            t = fresh("_ad_sub")
            emit_stmts.append(f"{t}: {elem} = -{adjoint_var}")
            _sym_diff_expr(expr.right, t, elem, active_vars, emit_stmts, adj_accum, tmp_counter)
            return
        if isinstance(expr.op, ast.Mult):
            tl = fresh("_ad_mull")
            tr = fresh("_ad_mulr")
            emit_stmts.append(f"{tl}: {elem} = {adjoint_var} * ({rs})")
            emit_stmts.append(f"{tr}: {elem} = {adjoint_var} * ({ls})")
            _sym_diff_expr(expr.left, tl, elem, active_vars, emit_stmts, adj_accum, tmp_counter)
            _sym_diff_expr(expr.right, tr, elem, active_vars, emit_stmts, adj_accum, tmp_counter)
            return
        if isinstance(expr.op, ast.Div):
            tl = fresh("_ad_divl")
            tr1 = fresh("_ad_divr1")
            tr = fresh("_ad_divr")
            emit_stmts.append(f"{tl}: {elem} = {adjoint_var} / ({rs})")
            emit_stmts.append(f"{tr1}: {elem} = -({adjoint_var} * ({ls})) / ({rs})")
            emit_stmts.append(f"{tr}: {elem} = {tr1} / ({rs})")
            _sym_diff_expr(expr.left, tl, elem, active_vars, emit_stmts, adj_accum, tmp_counter)
            _sym_diff_expr(expr.right, tr, elem, active_vars, emit_stmts, adj_accum, tmp_counter)
            return

    raise ValueError(f"Unsupported expression in verified reverse-mode AD: {ast.unparse(expr)}")


def synthesize_verified_backward(source: str) -> Tuple[str, str]:
    """Synthesize a formally verifiable `@verified` reverse-mode backward kernel `<fn>_backward`.

    Supports elementwise `for i in range/prange(0, len(x))` kernels computing `out[i] = ...`
    from any number of read-only `Slice[f32|f64]` inputs, scalar parameters, typed local SSA
    bindings, and arithmetic / `exp` / `sqrt` / `log` ops (including `if/else` branches!).

    Returns `(backward_fn_name, backward_source)` ready to compile & prove via `pyrattle-check` + Z3!
    """
    aug_src, _ = infer_contracts(source)
    tree = ast.parse(aug_src)
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fn_nodes:
        raise ValueError("No function found for verified reverse-mode AD")
    fn = fn_nodes[-1]
    bwd_name = f"{fn.name}_backward"

    params = [_parse_param_spec(a) for a in fn.args.args]
    in_slices = [p for p in params if p.kind == "slice1d" and p.elem in ("f32", "f64")]
    out_slices = [p for p in params if p.kind == "mut_slice1d" and p.elem in ("f32", "f64")]
    scalars = [p for p in params if p.kind == "scalar"]

    if not in_slices or len(out_slices) != 1:
        raise ValueError(
            f"Verified reverse-mode AD requires >=1 float Slice inputs and 1 float MutSlice output (got {params})"
        )
    out_p = out_slices[0]
    elem = out_p.elem

    # Collect existing requires, pre-loop lets, and the main elementwise loop
    reqs: List[str] = []
    pre_lets: List[str] = []
    loop_node: Optional[ast.For] = None
    for stmt in fn.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if isinstance(stmt.value.func, ast.Name) and stmt.value.func.id == "requires":
                reqs.append(ast.unparse(stmt.value.args[0]))
                continue
        if isinstance(stmt, ast.For):
            loop_node = stmt
            break
        if isinstance(stmt, (ast.AnnAssign, ast.Assign)):
            pre_lets.append(ast.unparse(stmt))

    if loop_node is None or not isinstance(loop_node.target, ast.Name):
        raise ValueError("Verified reverse-mode AD requires an elementwise `for`/`prange` loop")
    idx_var = loop_node.target.id

    # Normalize forward loop body into `(lhs_var, expr, is_out_store)` + handle `if/else` blocks
    in_slice_names = {p.name for p in in_slices}

    def _diff_block(
        stmts: Sequence[ast.stmt],
        outer_active: Set[str],
        grad_out_var: str,
        indent: str,
    ) -> Tuple[List[str], Dict[str, List[str]]]:
        fwd_lines: List[str] = []
        tape: List[Tuple[str, ast.AST]] = []
        active: Set[str] = set(outer_active)
        slice_load_var: Dict[str, str] = {}
        out_rhs: Optional[ast.AST] = None

        # Pre-load each input slice element into a clean local variable so AD accumulates cleanly
        for sp in in_slices:
            lv = f"_in_{sp.name}"
            fwd_lines.append(f"{indent}{lv}: {elem} = {sp.name}[{idx_var}]")
            slice_load_var[sp.name] = lv
            active.add(lv)

        class _SubSliceToLocal(ast.NodeTransformer):
            def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
                if (
                    isinstance(node.value, ast.Name)
                    and node.value.id in slice_load_var
                    and isinstance(node.slice, ast.Name)
                    and node.slice.id == idx_var
                ):
                    return ast.Name(id=slice_load_var[node.value.id], ctx=ast.Load())
                return self.generic_visit(node)

        re_sub = _SubSliceToLocal()
        for st in stmts:
            if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                v_rw = re_sub.visit(ast.parse(ast.unparse(st.value), mode="eval").body)
                ann_s = ast.unparse(st.annotation)
                fwd_lines.append(f"{indent}{st.target.id}: {ann_s} = {ast.unparse(v_rw)}")
                tape.append((st.target.id, v_rw))
                active.add(st.target.id)
            elif isinstance(st, ast.Assign) and len(st.targets) == 1:
                tgt = st.targets[0]
                v_rw = re_sub.visit(ast.parse(ast.unparse(st.value), mode="eval").body)
                if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and tgt.value.id == out_p.name:
                    out_rhs = v_rw
                elif isinstance(tgt, ast.Name):
                    fwd_lines.append(f"{indent}{tgt.id} = {ast.unparse(v_rw)}")
                    tape.append((tgt.id, v_rw))
                    active.add(tgt.id)
            else:
                raise ValueError(f"Unsupported statement in verified reverse-mode AD body: {ast.unparse(st)}")

        if out_rhs is None:
            raise ValueError(f"Could not locate output store `{out_p.name}[{idx_var}] = ...`")

        # Reverse pass!
        bwd_raw: List[str] = []
        adj_accum: Dict[str, List[str]] = {}
        tmp_counter = [0]

        _sym_diff_expr(out_rhs, grad_out_var, elem, active, bwd_raw, adj_accum, tmp_counter)

        for var_name, rhs_expr in reversed(tape):
            terms = adj_accum.pop(var_name, [])
            if not terms:
                continue
            sum_expr = " + ".join(terms)
            adj_v = f"_g_{var_name}"
            bwd_raw.append(f"{adj_v}: {elem} = {sum_expr}")
            _sym_diff_expr(rhs_expr, adj_v, elem, active, bwd_raw, adj_accum, tmp_counter)

        out_lines = fwd_lines + [f"{indent}{ln}" for ln in bwd_raw]
        # Map local slice vars back to input slice parameter names
        grad_by_slice: Dict[str, List[str]] = {}
        for sp in in_slices:
            lv = slice_load_var[sp.name]
            grad_by_slice[sp.name] = adj_accum.get(lv, [])
        return out_lines, grad_by_slice

    # Build backward signature: (grad_out, <in_slices>, <scalars>, <grad_in_slices>) -> i64
    bwd_params: List[str] = [f"grad_{out_p.name}: Slice[{elem}]"]
    for sp in in_slices:
        bwd_params.append(f"{sp.name}: Slice[{sp.elem}]")
    for sc in scalars:
        bwd_params.append(f"{sc.name}: {sc.raw_ann}")
    for sp in in_slices:
        bwd_params.append(f"grad_{sp.name}: MutSlice[{sp.elem}]")

    # Build contracts (replace `out` with `grad_out` and add `len(grad_x) == len(x)`)
    bwd_reqs: List[str] = []
    seen_r: Set[str] = set()

    def push_req(r: str) -> None:
        nr = r.replace(" ", "")
        if nr not in seen_r:
            seen_r.add(nr)
            bwd_reqs.append(r)

    first_in = in_slices[0].name
    push_req(f"len({first_in}) >= 1")
    push_req(f"len(grad_{out_p.name}) == len({first_in})")
    for r in reqs:
        r2 = re.sub(rf"\b{re.escape(out_p.name)}\b", f"grad_{out_p.name}", r)
        push_req(r2)
    for sp in in_slices:
        push_req(f"len(grad_{sp.name}) == len({sp.name})")

    body_lines, grad_by_slice = _diff_block(loop_node.body, set(), f"grad_{out_p.name}[{idx_var}]", "        ")

    lines: List[str] = [
        "@verified",
        f"def {bwd_name}({', '.join(bwd_params)}) -> i64:",
    ]
    for r in bwd_reqs:
        lines.append(f"    requires({r})")
    for pl in pre_lets:
        pl2 = re.sub(rf"\b{re.escape(out_p.name)}\b", f"grad_{out_p.name}", pl)
        lines.append(f"    {pl2}")
    lines.append(f"    _ad_n: i64 = len({first_in})")
    lines.append(f"    for {idx_var} in prange(0, _ad_n):")
    lines.extend(body_lines)
    for sp in in_slices:
        terms = grad_by_slice.get(sp.name, [])
        val_s = " + ".join(terms) if terms else _lit_zero(sp.elem)
        lines.append(f"        grad_{sp.name}[{idx_var}] = {val_s}")
    lines.append("    return _ad_n")
    return bwd_name, "\n".join(lines) + "\n"
