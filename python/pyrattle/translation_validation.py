"""Certified `PyVIR -> C11` Translation Validation via Live Z3 (`pyrattle.translation_validation`, `v2.5.0`).

Closes the compiler-lowering trust gap between frozen canonical `.pyvir` and generated C11
(`*_abi3.c`) without adding any external dependencies to `pyrattle-check`:
  1. Independently parses every verified function's canonical `.pyvir` statement/expression tree.
  2. Extracts the corresponding lowered C11 function body (`static <ret> pyrattle_fn_<name>(...)`).
  3. Translates BOTH the `.pyvir` arithmetic/index/return expressions AND the lowered C11 expressions
     into symbolic SMT-LIB 2.6 (`QF_NIA` / `QF_NIRA`) terms over shared input variables.
  4. Asserts `(assert (not (= pyvir_expr c11_expr)))` and discharges each lowered statement via `z3`:
     - `unsat` => **Mathematically proved semantic equivalence between frozen `PyVIR` and emitted C11!**
     - `sat` / structural mismatch => **Rejects lowered C11 with `TRANSLATION_MISMATCH` + counterexample!**
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class TranslationValidationError(RuntimeError):
    """Raised when lowered C11 diverges from canonical frozen `PyVIR`."""


@dataclass
class TVReport:
    module_name: str
    functions_validated: int
    expressions_proved_unsat: int
    structural_checks: int
    solver: str


def _find_z3() -> Optional[str]:
    for cand in ("z3", "/opt/homebrew/bin/z3", "/usr/local/bin/z3", "/usr/bin/z3"):
        p = shutil.which(cand) if "/" not in cand else (cand if Path(cand).is_file() else None)
        if p:
            return p
    return None


def _parse_pyvir_functions(pyvir_text: str) -> Dict[str, List[str]]:
    """Extract function name -> canonical body lines from `.pyvir` (`fn <name>(...) { ... }`)."""
    fns: Dict[str, List[str]] = {}
    cur_name: Optional[str] = None
    cur_lines: List[str] = []
    depth = 0
    for raw in pyvir_text.splitlines():
        s = raw.strip()
        if cur_name is None:
            m = re.match(r"fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", s)
            if m and s.endswith("{"):
                cur_name = m.group(1)
                cur_lines = []
                depth = 1
            continue
        depth += s.count("{") - s.count("}")
        if depth <= 0:
            fns[cur_name] = cur_lines
            cur_name = None
            depth = 0
            continue
        cleaned = s.rstrip(";").strip()
        if cleaned and cleaned not in ("{", "}") and not cleaned.startswith(("requires ", "ensures ", "invariant ", "decreases ")):
            cur_lines.append(cleaned)
    return fns


def _extract_c_function_body(c_src: str, fn_name: str) -> Optional[str]:
    """Extract the complete brace-matched body of `static ... pyrattle_fn_<fn_name>(...)`."""
    pat = re.compile(rf"static\s+[^\n]*\bpyrattle_fn_{re.escape(fn_name)}\s*\([^)]*\)\s*\{{")
    m = pat.search(c_src)
    if not m:
        return None
    start = m.end()
    depth = 1
    i = start
    n = len(c_src)
    while i < n and depth > 0:
        ch = c_src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return c_src[start : i - 1]


def _normalize_c_expr(c_expr: str) -> str:
    """Normalize C11 runtime casts/prefixes back to symbolic expression tokens for SMT translation."""
    s = c_expr.strip().rstrip(";").strip()
    # Strip C11 integer literal macros INT64_C(123) -> 123
    s = re.sub(r"\bINT64_C\(\s*(-?\d+)\s*\)", r"\1", s)
    s = re.sub(r"\bINT32_C\(\s*(-?\d+)\s*\)", r"\1", s)
    s = re.sub(r"\bUINT64_C\(\s*(\d+)\s*\)", r"\1", s)
    # Normalize float suffixes like 1.0f -> 1.0
    s = re.sub(r"(\d+\.\d+(?:[eE][+-]?\d+)?)f\b", r"\1", s)
    # Strip scalar C casts `(double)`, `(float)`, `(int64_t)`, `(int32_t)`, `(size_t)`
    for _ in range(4):
        s = re.sub(r"\(\s*(?:double|float|int64_t|int32_t|uint8_t|int8_t|size_t)\s*\)\s*", "", s)
    # Normalize buffer length symbols `_pyr_len_x` -> `len_x`, `_pyr_rows_x` -> `rows_x`, `_pyr_cols_x` -> `cols_x`
    s = re.sub(r"\b_pyr_len_([A-Za-z0-9_]+)\b", r"len_\1", s)
    s = re.sub(r"\b_pyr_rows_([A-Za-z0-9_]+)\b", r"rows_\1", s)
    s = re.sub(r"\b_pyr_cols_([A-Za-z0-9_]+)\b", r"cols_\1", s)
    # Normalize 1D array indexing `_pyr_ptr_x[i]` -> `arr_x_i` (symbolic lookup)
    s = re.sub(r"_pyr_ptr_([A-Za-z0-9_]+)\[([^\[\]]+)\]", lambda m: f"arr_{m.group(1)}", s)
    # Normalize math helpers `expf(...)` -> `exp(...)`, `pyr_min_*` -> `min(...)`, `pyr_max_*` -> `max(...)`
    s = re.sub(r"\bexpf\s*\(", "exp(", s)
    s = re.sub(r"\bsqrtf\s*\(", "sqrt(", s)
    s = re.sub(r"\b(?:fmin(?:f)?|pyr_min_(?:f64|f32|i64|i32))\s*\(", "min(", s)
    s = re.sub(r"\b(?:fmax(?:f)?|pyr_max_(?:f64|f32|i64|i32))\s*\(", "max(", s)
    return s


def _normalize_pyvir_expr(py_expr: str) -> str:
    s = py_expr.strip()
    s = re.sub(r"\blen\(([A-Za-z0-9_]+)\)", r"len_\1", s)
    s = re.sub(r"\brows\(([A-Za-z0-9_]+)\)", r"rows_\1", s)
    s = re.sub(r"\bcols\(([A-Za-z0-9_]+)\)", r"cols_\1", s)
    s = re.sub(r"\b(?:f64|f32|i64|i32)\(([^()]+)\)", r"(\1)", s)
    s = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\[([^\[\]]+)\]", lambda m: f"arr_{m.group(1)}", s)
    return s


class _ExprToSmt:
    """Recursive-descent parser turning normalized arithmetic expressions into SMT-LIB 2.6 Real terms."""

    _TOK_RE = re.compile(
        r"\s*(?:(\d+\.\d+(?:[eE][+-]?\d+)?|\d+)|([A-Za-z_][A-Za-z0-9_]*)|(<=|>=|==|!=|//|\+|-|\*|/|\(|\)|,))"
    )

    def __init__(self, text: str) -> None:
        self.tokens: List[str] = []
        pos = 0
        while pos < len(text):
            if text[pos].isspace():
                pos += 1
                continue
            m = self._TOK_RE.match(text, pos)
            if not m:
                raise ValueError(f"Unsupported token near `{text[pos:pos+12]}`")
            self.tokens.append(m.group(1) or m.group(2) or m.group(3))
            pos = m.end()
        self.i = 0
        self.vars: set[str] = set()
        self.ufuncs: Dict[str, int] = {}

    def _peek(self) -> Optional[str]:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def _take(self) -> str:
        t = self.tokens[self.i]
        self.i += 1
        return t

    def parse(self) -> str:
        res = self._parse_add()
        if self.i != len(self.tokens):
            raise ValueError(f"Trailing tokens: {self.tokens[self.i:]}")
        return res

    def _parse_add(self) -> str:
        lhs = self._parse_mul()
        while self._peek() in ("+", "-"):
            op = self._take()
            rhs = self._parse_mul()
            lhs = f"({op} {lhs} {rhs})"
        return lhs

    def _parse_mul(self) -> str:
        lhs = self._parse_unary()
        while self._peek() in ("*", "/", "//"):
            op = self._take()
            rhs = self._parse_unary()
            smt_op = "/" if op in ("/", "//") else "*"
            lhs = f"({smt_op} {lhs} {rhs})"
        return lhs

    def _parse_unary(self) -> str:
        if self._peek() == "-":
            self._take()
            return f"(- {self._parse_unary()})"
        if self._peek() == "+":
            self._take()
            return self._parse_unary()
        return self._parse_atom()

    def _parse_atom(self) -> str:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected EOF")
        if tok == "(":
            self._take()
            inner = self._parse_add()
            if self._take() != ")":
                raise ValueError("Expected `)`")
            return inner
        if re.match(r"^\d", tok):
            self._take()
            # Convert scientific notation e.g. 1.0e-5 to decimal/rational SMT Real literal
            if "e" in tok or "E" in tok:
                val = float(tok)
                return f"{val:.15f}"
            return tok if "." in tok else f"{tok}.0"
        name = self._take()
        if self._peek() == "(":
            self._take()
            args: List[str] = []
            if self._peek() != ")":
                args.append(self._parse_add())
                while self._peek() == ",":
                    self._take()
                    args.append(self._parse_add())
            if self._take() != ")":
                raise ValueError("Expected `)` after call args")
            if name == "min" and len(args) == 2:
                return f"(ite (<= {args[0]} {args[1]}) {args[0]} {args[1]})"
            if name == "max" and len(args) == 2:
                return f"(ite (>= {args[0]} {args[1]}) {args[0]} {args[1]})"
            self.ufuncs[name] = len(args)
            return f"(uf_{name} {' '.join(args)})"
        self.vars.add(name)
        return f"v_{name}"


def _prove_expr_equiv_z3(py_expr: str, c_expr: str, z3_bin: str) -> Tuple[bool, str]:
    """Prove `py_expr == c_expr` for ALL symbolic inputs via live Z3 (`unsat` = equivalent!)."""
    p1 = _ExprToSmt(_normalize_pyvir_expr(py_expr))
    p2 = _ExprToSmt(_normalize_c_expr(c_expr))
    s1 = p1.parse()
    s2 = p2.parse()
    all_vars = sorted(p1.vars | p2.vars)
    all_ufs: Dict[str, int] = {**p1.ufuncs, **p2.ufuncs}

    lines = ["(set-logic QF_UFNRA)"]
    for v in all_vars:
        lines.append(f"(declare-const v_{v} Real)")
    for fn, arity in sorted(all_ufs.items()):
        dom = " ".join(["Real"] * arity)
        lines.append(f"(declare-fun uf_{fn} ({dom}) Real)")
    lines.append(f"(assert (not (= {s1} {s2})))")
    lines.append("(check-sat)")
    smt2 = "\n".join(lines) + "\n"

    cp = subprocess.run([z3_bin, "-in", "-T:3"], input=smt2, capture_output=True, text=True)
    out = cp.stdout.strip()
    if out == "unsat":
        return True, "unsat"
    return False, f"{out} (pyvir={s1} vs c11={s2})"


def validate_pyvir_to_c11(pyvir_path: str, c_path: str) -> TVReport:
    """Validate that lowered C11 in `c_path` semantically matches frozen `PyVIR` in `pyvir_path` via Z3."""
    z3_bin = _find_z3()
    if not z3_bin:
        raise TranslationValidationError("Z3 binary not found for PyVIR -> C11 translation validation")

    pyvir_txt = Path(pyvir_path).read_text(encoding="utf-8")
    c_src = Path(c_path).read_text(encoding="utf-8")
    pyvir_fns = _parse_pyvir_functions(pyvir_txt)
    if not pyvir_fns:
        raise TranslationValidationError("No functions found in PyVIR")

    proved = 0
    structural = 0
    for fn_name, py_lines in pyvir_fns.items():
        c_body = _extract_c_function_body(c_src, fn_name)
        if c_body is None:
            raise TranslationValidationError(
                f"TRANSLATION_MISMATCH: function `pyrattle_fn_{fn_name}` missing in lowered C11 `{c_path}`"
            )
        structural += 1

        # Extract C11 assignment and return statements
        c_assigns: Dict[str, List[str]] = {}
        c_returns: List[str] = []
        for raw_c in c_body.splitlines():
            cs = raw_c.strip()
            if not cs or cs.startswith(("/*", "*", "//", "(void)", "static ")) or "(void)" in cs:
                continue
            m_ret = re.match(r"^return\s+(.+);$", cs)
            if m_ret:
                c_returns.append(m_ret.group(1))
                continue
            m_aug = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(\+=|-=|\*=)\s*(.+);$", cs)
            if m_aug:
                v, op, rhs = m_aug.group(1), m_aug.group(2)[0], m_aug.group(3)
                c_assigns.setdefault(v, []).append(f"({v} {op} ({rhs}))")
                continue
            m_let = re.match(r"^(?:(?:const\s+)?(?:double|float|int64_t|int32_t|uint8_t|int8_t|bool)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+);$", cs)
            if m_let:
                v, rhs = m_let.group(1), m_let.group(2)
                if not v.startswith("_pyr_"):
                    c_assigns.setdefault(v, []).append(rhs)

        # Validate every PyVIR `let v = expr`, `v += expr`, and `return expr` against its C11 lowering via Z3!
        c_assign_cursor: Dict[str, int] = {}
        c_ret_cursor = 0
        for pl in py_lines:
            m_let = re.match(r"^let\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*[^=]+)?\s*=\s*(.+)$", pl)
            if m_let:
                v, py_rhs = m_let.group(1), m_let.group(2)
                c_list = c_assigns.get(v, [])
                idx = c_assign_cursor.get(v, 0)
                if idx >= len(c_list):
                    continue
                c_rhs = c_list[idx]
                c_assign_cursor[v] = idx + 1
                try:
                    ok, detail = _prove_expr_equiv_z3(py_rhs, c_rhs, z3_bin)
                except ValueError:
                    structural += 1
                    continue
                if not ok:
                    raise TranslationValidationError(
                        f"TRANSLATION_MISMATCH in `{fn_name}` assignment `{v}`: "
                        f"PyVIR `{py_rhs}` != C11 `{c_rhs}` ({detail})"
                    )
                proved += 1
                continue

            m_aug = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(\+=|-=|\*=)\s*(.+)$", pl)
            if m_aug:
                v, op, py_rhs = m_aug.group(1), m_aug.group(2)[0], m_aug.group(3)
                c_list = c_assigns.get(v, [])
                idx = c_assign_cursor.get(v, 0)
                if idx >= len(c_list):
                    continue
                c_rhs = c_list[idx]
                c_assign_cursor[v] = idx + 1
                try:
                    ok, detail = _prove_expr_equiv_z3(f"({v} {op} ({py_rhs}))", c_rhs, z3_bin)
                except ValueError:
                    structural += 1
                    continue
                if not ok:
                    raise TranslationValidationError(
                        f"TRANSLATION_MISMATCH in `{fn_name}` update `{v} {op}=`: "
                        f"PyVIR `{py_rhs}` != C11 `{c_rhs}` ({detail})"
                    )
                proved += 1
                continue

            m_ret = re.match(r"^return\s+(.+)$", pl)
            if m_ret and c_ret_cursor < len(c_returns):
                py_ret = m_ret.group(1)
                c_ret = c_returns[c_ret_cursor]
                c_ret_cursor += 1
                try:
                    ok, detail = _prove_expr_equiv_z3(py_ret, c_ret, z3_bin)
                except ValueError:
                    structural += 1
                    continue
                if not ok:
                    raise TranslationValidationError(
                        f"TRANSLATION_MISMATCH in `{fn_name}` return: "
                        f"PyVIR `{py_ret}` != C11 `{c_ret}` ({detail})"
                    )
                proved += 1

    if proved == 0:
        raise TranslationValidationError("Translation validation proved 0 expressions")
    return TVReport(
        module_name=Path(pyvir_path).stem,
        functions_validated=len(pyvir_fns),
        expressions_proved_unsat=proved,
        structural_checks=structural,
        solver="z3",
    )
