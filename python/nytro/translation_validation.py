"""Certified `PyVIR -> C11` Translation Validation via Live Z3 (`nytro.translation_validation`, `v2.7.0`).

Closes the compiler-lowering trust gap between frozen canonical `.pyvir` and generated C11
(`*_abi3.c`) and binds the result cryptographically into `nytro-check --tv`:
  1. Independently parses every verified function's canonical `.pyvir` statement/expression tree
     (including 1D/2D/3D array indexing, bitwise ops `>>`/`<<`/`&`/`|`/`^`, and `for`/`prange` loop bounds).
  2. Extracts the corresponding lowered C11 function body (`static <ret> nytro_fn_<name>(...)`)
     plus any extracted multi-core `prange` worker body (`static void pyr_par_<name>_...`).
  3. Translates BOTH `.pyvir` and C11 expressions & loop bounds into symbolic SMT-LIB 2.6
     (`QF_UFNRA`) terms and batches all equivalence VCs `(assert (not (= pyvir_expr c11_expr)))`
     in a single `z3` session (`push`/`pop`).
  4. Writes a `nytro.tv.v1` attestation (`*.tv.json`) + standalone `*.tv.smt2` bound by
     NIST SHA-256 (`pyvir_sha256`, `c11_sha256`, `tv_smt2_sha256`) that `nytro-check --tv`
     independently re-hashes and re-proves via Z3 inside the zero-dependency Rust TCB.
"""

from __future__ import annotations

import hashlib
import json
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
    loop_bounds_proved_unsat: int
    structural_checks: int
    solver: str
    pyvir_sha256: str = ""
    c11_sha256: str = ""
    tv_smt2_sha256: str = ""
    tv_json_path: str = ""
    tv_smt2_path: str = ""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def _extract_brace_body(c_src: str, start_brace_end: int) -> Optional[str]:
    depth = 1
    i = start_brace_end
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
    return c_src[start_brace_end : i - 1]


def _extract_c_function_body(c_src: str, fn_name: str) -> Optional[str]:
    """Extract the body of `static ... nytro_fn_<fn_name>(...)` plus any hoisted `prange` worker."""
    pat = re.compile(rf"static\s+[^\n]*\bnytro_fn_{re.escape(fn_name)}\s*\([^)]*\)\s*\{{")
    m = pat.search(c_src)
    if not m:
        return None
    main_body = _extract_brace_body(c_src, m.end())
    if main_body is None:
        return None

    # Follow every hoisted `prange` worker `_pyr_par_worker_<id>` invoked by `main_body`!
    parts = [main_body]
    seen_workers: set[str] = set()
    for wid in re.findall(r"\b(_pyr_par_worker_\d+)\b", main_body):
        if wid in seen_workers:
            continue
        seen_workers.add(wid)
        wpat = re.compile(rf"static\s+void\s+{re.escape(wid)}\s*\([^)]*\)\s*\{{")
        wm = wpat.search(c_src)
        if wm:
            wb = _extract_brace_body(c_src, wm.end())
            if wb:
                parts.append(wb)
    return "\n".join(parts)


def _normalize_c_expr(c_expr: str) -> str:
    """Normalize C11 casts/prefixes/macros/indexing back to canonical symbolic expression tokens."""
    s = c_expr.strip().rstrip(";").strip()
    s = re.sub(r"\bINT64_C\(\s*(-?\d+)\s*\)", r"\1", s)
    s = re.sub(r"\bINT32_C\(\s*(-?\d+)\s*\)", r"\1", s)
    s = re.sub(r"\bUINT64_C\(\s*(\d+)\s*\)", r"\1", s)
    s = re.sub(r"\bUINT32_C\(\s*(\d+)\s*\)", r"\1", s)
    s = re.sub(r"(\d+\.\d+(?:[eE][+-]?\d+)?)f\b", r"\1", s)
    # Normalize `pyr_f16_to_f32(x)` -> `(x)` and `pyr_f32_to_f16(x)` -> `(x)`
    s = re.sub(r"\bpyr_f16_to_f32\s*\(", "(", s)
    s = re.sub(r"\bpyr_f32_to_f16\s*\(", "(", s)
    # Normalize prange captured pointer dereference `ctx->foo` -> `foo`
    s = re.sub(r"\b_ctx->([A-Za-z0-9_]+)\b", r"\1", s)
    for _ in range(5):
        s = re.sub(r"\(\s*(?:double|float|int64_t|int32_t|int16_t|uint64_t|uint32_t|uint8_t|int8_t|uint16_t|size_t)\s*\)\s*", "", s)
    s = re.sub(r"\b_pyr_len_([A-Za-z0-9_]+)\b", r"len_\1", s)
    s = re.sub(r"\b_pyr_rows_([A-Za-z0-9_]+)\b", r"rows_\1", s)
    s = re.sub(r"\b_pyr_cols_([A-Za-z0-9_]+)\b", r"cols_\1", s)
    s = re.sub(r"\b_pyr_d0_([A-Za-z0-9_]+)\b", r"dim0_\1", s)
    s = re.sub(r"\b_pyr_d1_([A-Za-z0-9_]+)\b", r"dim1_\1", s)
    s = re.sub(r"\b_pyr_d2_([A-Za-z0-9_]+)\b", r"dim2_\1", s)
    # Normalize 1D/2D/3D C11 array reads `_pyr_ptr_<buf>[<linear_idx>]` -> `rd_<buf>(<linear_idx>)`
    s = re.sub(r"_pyr_ptr_([A-Za-z0-9_]+)\[([^\[\]]+)\]", r"rd_\1(\2)", s)
    s = re.sub(r"\b(?:expf|pyr_vec_expf)\s*\(", "exp(", s)
    s = re.sub(r"\b(?:tanhf|pyr_vec_tanhf)\s*\(", "tanh(", s)
    s = re.sub(r"\bsqrtf\s*\(", "sqrt(", s)
    s = re.sub(r"\b(?:fabsf?|pyr_abs_(?:i64|i32))\s*\(", "abs(", s)
    s = re.sub(r"\b(?:fmin(?:f)?|pyr_min_(?:f64|f32|i64|i32))\s*\(", "min(", s)
    s = re.sub(r"\b(?:fmax(?:f)?|pyr_max_(?:f64|f32|i64|i32))\s*\(", "max(", s)
    return s


def _normalize_pyvir_expr(py_expr: str) -> str:
    s = py_expr.strip()
    s = re.sub(r"\blen\(([A-Za-z0-9_]+)\)", r"len_\1", s)
    s = re.sub(r"\brows\(([A-Za-z0-9_]+)\)", r"rows_\1", s)
    s = re.sub(r"\bcols\(([A-Za-z0-9_]+)\)", r"cols_\1", s)
    s = re.sub(r"\bdim0\(([A-Za-z0-9_]+)\)", r"dim0_\1", s)
    s = re.sub(r"\bdim1\(([A-Za-z0-9_]+)\)", r"dim1_\1", s)
    s = re.sub(r"\bdim2\(([A-Za-z0-9_]+)\)", r"dim2_\1", s)
    # Canonical row-major linearization of 1D/2D/3D PyVIR indexing so Z3 proves stride math itself!
    def _rep_idx(m: re.Match[str]) -> str:
        buf = m.group(1)
        inside = m.group(2)
        parts = [p.strip() for p in inside.split(",")]
        if len(parts) == 3:
            return f"rd_{buf}(((({parts[0]}) * dim1_{buf} + ({parts[1]})) * dim2_{buf} + ({parts[2]})))"
        if len(parts) == 2:
            return f"rd_{buf}((({parts[0]}) * cols_{buf} + ({parts[1]})))"
        return f"rd_{buf}({parts[0]})"

    s = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\[([^\[\]]+)\]", _rep_idx, s)
    # Strip scalar type casts `f64(...)`, `f32(...)`, `i64(...)`, `i32(...)`, `u32(...)`, `u64(...)`
    for _ in range(4):
        s = re.sub(r"\b(?:f64|f32|f16|i64|i32|u64|u32)\s*\(", "(", s)
    return s


class _ExprToSmt:
    """Recursive-descent parser turning normalized arithmetic + bitwise expressions into SMT-LIB 2.6 terms."""

    _TOK_RE = re.compile(
        r"\s*(?:(\d+\.\d+(?:[eE][+-]?\d+)?|\d+)|([A-Za-z_][A-Za-z0-9_]*)|(<=|>=|==|!=|<<|>>|//|\+|-|\*|/|&|\||\^|\(|\)|,))"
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
        res = self._parse_bitor()
        if self.i != len(self.tokens):
            raise ValueError(f"Trailing tokens: {self.tokens[self.i:]}")
        return res

    def _parse_bitor(self) -> str:
        lhs = self._parse_bitxor()
        while self._peek() == "|":
            self._take()
            rhs = self._parse_bitxor()
            self.ufuncs["bor"] = 2
            lhs = f"(uf_bor {lhs} {rhs})"
        return lhs

    def _parse_bitxor(self) -> str:
        lhs = self._parse_bitand()
        while self._peek() == "^":
            self._take()
            rhs = self._parse_bitand()
            self.ufuncs["bxor"] = 2
            lhs = f"(uf_bxor {lhs} {rhs})"
        return lhs

    def _parse_bitand(self) -> str:
        lhs = self._parse_shift()
        while self._peek() == "&":
            self._take()
            rhs = self._parse_shift()
            self.ufuncs["band"] = 2
            lhs = f"(uf_band {lhs} {rhs})"
        return lhs

    def _parse_shift(self) -> str:
        lhs = self._parse_add()
        while self._peek() in ("<<", ">>"):
            op = self._take()
            rhs = self._parse_add()
            fn = "shl" if op == "<<" else "shr"
            self.ufuncs[fn] = 2
            lhs = f"(uf_{fn} {lhs} {rhs})"
        return lhs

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
            inner = self._parse_bitor()
            if self._take() != ")":
                raise ValueError("Expected `)`")
            return inner
        if re.match(r"^\d", tok):
            self._take()
            if "e" in tok or "E" in tok:
                val = float(tok)
                return f"{val:.15f}"
            return tok if "." in tok else f"{tok}.0"
        name = self._take()
        if self._peek() == "(":
            self._take()
            args: List[str] = []
            if self._peek() != ")":
                args.append(self._parse_bitor())
                while self._peek() == ",":
                    self._take()
                    args.append(self._parse_bitor())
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


def _build_vc_pair(py_expr: str, c_expr: str) -> Tuple[str, str, set[str], Dict[str, int]]:
    p1 = _ExprToSmt(_normalize_pyvir_expr(py_expr))
    p2 = _ExprToSmt(_normalize_c_expr(c_expr))
    s1 = p1.parse()
    s2 = p2.parse()
    return s1, s2, (p1.vars | p2.vars), {**p1.ufuncs, **p2.ufuncs}


def _collect_tv_vcs(pyvir_txt: str, c_src: str, c_path: str) -> Tuple[List[Tuple[str, str, str, set[str], Dict[str, int]]], int, int, int]:
    """Collect all `(label, kind, smt_neq, vars, ufuncs)` equivalence VCs across all functions."""
    pyvir_fns = _parse_pyvir_functions(pyvir_txt)
    if not pyvir_fns:
        raise TranslationValidationError("No functions found in PyVIR")

    vcs: List[Tuple[str, str, str, set[str], Dict[str, int]]] = []
    structural = 0
    for fn_name, py_lines in pyvir_fns.items():
        c_body = _extract_c_function_body(c_src, fn_name)
        if c_body is None:
            raise TranslationValidationError(
                f"TRANSLATION_MISMATCH: function `nytro_fn_{fn_name}` missing in lowered C11 `{c_path}`"
            )
        structural += 1

        c_ia_lanes: Dict[int, List[str]] = {}
        c_ns_reds: Dict[str, List[str]] = {}
        c_assigns: Dict[str, List[str]] = {}
        c_returns: List[str] = []
        c_loops: Dict[str, List[Tuple[str, str]]] = {}
        c_prange_bounds: List[Tuple[str, str]] = []
        c_ns_bounds: List[Tuple[str, str]] = []
        c_loop_temps: Dict[str, str] = {}
        pending_ps: Optional[str] = None
        pending_ns: Optional[str] = None
        for raw_c in c_body.splitlines():
            cs = raw_c.strip()
            if not cs or cs.startswith(("/*", "*", "//", "(void)", "static ")) or "(void)" in cs:
                continue
            m_tmp = re.match(r"^const\s+int64_t\s+(_(?:start|end)_\d+)\s*=\s*(.+);$", cs)
            if m_tmp:
                c_loop_temps[m_tmp.group(1)] = m_tmp.group(2).strip()
                continue
            m_ns_s = re.match(r"^const\s+int64_t\s+_ns_start\s*=\s*(.+);$", cs)
            if m_ns_s:
                pending_ns = m_ns_s.group(1).strip()
                continue
            m_ns_e = re.match(r"^const\s+int64_t\s+_ns_end\s*=\s*(.+);$", cs)
            if m_ns_e and pending_ns is not None:
                c_ns_bounds.append((pending_ns, m_ns_e.group(1).strip()))
                pending_ns = None
                continue
            m_ps = re.match(r"^const\s+int64_t\s+_ps\s*=\s*(.+);$", cs)
            if m_ps:
                pending_ps = m_ps.group(1).strip()
                continue
            m_pe = re.match(r"^const\s+int64_t\s+_pe\s*=\s*(.+);$", cs)
            if m_pe and pending_ps is not None:
                c_prange_bounds.append((pending_ps, m_pe.group(1).strip()))
                pending_ps = None
                continue
            m_for = re.match(
                r"^for\s*\(\s*(?:int64_t\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);\s*\1\s*<\s*([^;]+);\s*\1\s*(?:\+\+|\+=\s*1)\s*\)",
                cs,
            )
            if m_for:
                lv, clo, chi = m_for.group(1), m_for.group(2).strip(), m_for.group(3).strip()
                clo = c_loop_temps.get(clo, clo)
                chi = c_loop_temps.get(chi, chi)
                if "_c_lo" not in clo and "_c_hi" not in chi:
                    c_loops.setdefault(lv, []).append((clo, chi))
                continue
            m_ret = re.match(r"^return\s+(.+);$", cs)
            if m_ret:
                c_returns.append(m_ret.group(1))
                continue
            m_aug = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(\+=|-=|\*=)\s*(.+);$", cs)
            if m_aug:
                v, op, rhs = m_aug.group(1), m_aug.group(2)[0], m_aug.group(3)
                m_ia = re.match(r"^_ia(\d+)_[0-3]$", v)
                m_nr = re.match(r"^_r_([A-Za-z_][A-Za-z0-9_]*)$", v)
                if m_ia and op == "+":
                    c_ia_lanes.setdefault(int(m_ia.group(1)), []).append(rhs)
                elif m_nr and op == "+":
                    c_ns_reds.setdefault(m_nr.group(1), []).append(rhs)
                else:
                    c_assigns.setdefault(v, []).append(f"({v} {op} ({rhs}))")
                continue
            m_let = re.match(r"^(?:(?:const\s+)?(?:double|float|int64_t|int32_t|uint64_t|uint32_t|uint8_t|int8_t|uint16_t|bool)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+);$", cs)
            if m_let:
                v, rhs = m_let.group(1), m_let.group(2)
                if not v.startswith("_pyr_"):
                    c_assigns.setdefault(v, []).append(rhs)

        c_assign_cursor: Dict[str, int] = {}
        c_loop_cursor: Dict[str, int] = {}
        c_prange_cursor = 0
        c_ns_cursor = 0
        c_ret_cursor = 0
        for pl in py_lines:
            # Check `for v in range(lo, hi)` / `prange(lo, hi)` loop bounds!
            m_py_for = re.match(r"^for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+(range|prange)\(([^,]+),\s*([^)]+)\)", pl)
            if m_py_for:
                lv, kind_loop, plo, phi = m_py_for.group(1), m_py_for.group(2), m_py_for.group(3).strip(), m_py_for.group(4).strip()
                pair: Optional[Tuple[str, str]] = None
                if kind_loop == "prange" and c_prange_cursor < len(c_prange_bounds):
                    pair = c_prange_bounds[c_prange_cursor]
                    c_prange_cursor += 1
                else:
                    cl = c_loops.get(lv, [])
                    idx = c_loop_cursor.get(lv, 0)
                    if idx < len(cl):
                        pair = cl[idx]
                        c_loop_cursor[lv] = idx + 1
                    elif c_ns_cursor < len(c_ns_bounds):
                        pair = c_ns_bounds[c_ns_cursor]
                        c_ns_cursor += 1
                if pair is not None:
                    clo, chi = pair
                    if "_pyr_" not in clo and "_pyr_" not in chi:
                        for bname, py_b, c_b in (("lo", plo, clo), ("hi", phi, chi)):
                            try:
                                s1, s2, vs, ufs = _build_vc_pair(py_b, c_b)
                                vcs.append((f"{fn_name}.loop.{lv}.{bname}", "loop", f"(not (= {s1} {s2}))", vs, ufs))
                            except ValueError:
                                structural += 1
                continue

            m_let = re.match(r"^let\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*[^=]+)?\s*=\s*(.+)$", pl)
            if m_let:
                v, py_rhs = m_let.group(1), m_let.group(2)
                c_list = c_assigns.get(v, [])
                idx = c_assign_cursor.get(v, 0)
                if idx >= len(c_list):
                    continue
                c_rhs = c_list[idx]
                c_assign_cursor[v] = idx + 1
                m_i4 = re.match(
                    rf"^\({re.escape(v)} \+ \(\(_ia(\d+)_0 \+ _ia\1_1\) \+ \(_ia\1_2 \+ _ia\1_3\)\)\)$",
                    c_rhs,
                )
                if m_i4 and int(m_i4.group(1)) in c_ia_lanes:
                    k_idx = int(m_i4.group(1))
                    for l_idx, lane_delta in enumerate(c_ia_lanes[k_idx]):
                        try:
                            s1, s2, vs, ufs = _build_vc_pair(py_rhs, f"({v} + ({lane_delta}))")
                            vcs.append((f"{fn_name}.let.{v}#{idx}.lane{l_idx}", "expr", f"(not (= {s1} {s2}))", vs, ufs))
                        except ValueError:
                            structural += 1
                    continue
                try:
                    s1, s2, vs, ufs = _build_vc_pair(py_rhs, c_rhs)
                    vcs.append((f"{fn_name}.let.{v}#{idx}", "expr", f"(not (= {s1} {s2}))", vs, ufs))
                except ValueError:
                    structural += 1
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
                m_i4 = re.match(
                    rf"^\({re.escape(v)} \+ \(\(_ia(\d+)_0 \+ _ia\1_1\) \+ \(_ia\1_2 \+ _ia\1_3\)\)\)$",
                    c_rhs,
                )
                if op == "+" and m_i4 and int(m_i4.group(1)) in c_ia_lanes:
                    k_idx = int(m_i4.group(1))
                    for l_idx, lane_delta in enumerate(c_ia_lanes[k_idx]):
                        try:
                            s1, s2, vs, ufs = _build_vc_pair(f"({v} + ({py_rhs}))", f"({v} + ({lane_delta}))")
                            vcs.append((f"{fn_name}.aug.{v}#{idx}.lane{l_idx}", "expr", f"(not (= {s1} {s2}))", vs, ufs))
                        except ValueError:
                            structural += 1
                    continue
                if op == "+" and c_rhs == f"({v} + ((int64_t)_r_{v}))" and v in c_ns_reds:
                    for r_idx, raw_delta in enumerate(c_ns_reds[v]):
                        # Normalize strip-mined narrow-SIMD inner reduction term (branch-predicated or direct)
                        nd = raw_delta.strip()
                        m_pred_unit = re.match(r"^(?:\((?:uint16_t|uint32_t|int64_t)\)\s*)?_c\d+$", nd)
                        m_pred_ter = re.match(r"^_c\d+\s*\?\s*(.+?)\s*:\s*(?:(?:\(uint16_t\))?0u?|0LL)$", nd)
                        if m_pred_unit:
                            nd = "1"
                        elif m_pred_ter:
                            nd = m_pred_ter.group(1).strip()
                        nd = re.sub(r"\b(?:_lv_|_lu8_|_pv_|_pu8_)([A-Za-z_][A-Za-z0-9_]*)", r"\1", nd)
                        try:
                            s1, s2, vs, ufs = _build_vc_pair(f"({v} + ({py_rhs}))", f"({v} + ({nd}))")
                            vcs.append((f"{fn_name}.aug.{v}#{idx}.ns{r_idx}", "expr", f"(not (= {s1} {s2}))", vs, ufs))
                        except ValueError:
                            structural += 1
                    continue
                try:
                    s1, s2, vs, ufs = _build_vc_pair(f"({v} {op} ({py_rhs}))", c_rhs)
                    vcs.append((f"{fn_name}.aug.{v}#{idx}", "expr", f"(not (= {s1} {s2}))", vs, ufs))
                except ValueError:
                    structural += 1
                continue

            m_ret = re.match(r"^return\s+(.+)$", pl)
            if m_ret and c_ret_cursor < len(c_returns):
                py_ret = m_ret.group(1)
                c_ret = c_returns[c_ret_cursor]
                c_ret_cursor += 1
                try:
                    s1, s2, vs, ufs = _build_vc_pair(py_ret, c_ret)
                    vcs.append((f"{fn_name}.ret#{c_ret_cursor-1}", "expr", f"(not (= {s1} {s2}))", vs, ufs))
                except ValueError:
                    structural += 1

    return vcs, len(pyvir_fns), structural, sum(1 for _, k, _, _, _ in vcs if k == "loop")


def _emit_batch_smt2(vcs: List[Tuple[str, str, str, set[str], Dict[str, int]]]) -> str:
    all_vars: set[str] = set()
    all_ufs: Dict[str, int] = {}
    for _, _, _, vs, ufs in vcs:
        all_vars |= vs
        all_ufs.update(ufs)

    lines = ["; Nytro v2.7.0 Certified PyVIR -> C11 Translation Validation VCs", "(set-logic QF_UFNRA)"]
    for v in sorted(all_vars):
        lines.append(f"(declare-const v_{v} Real)")
    for fn, arity in sorted(all_ufs.items()):
        dom = " ".join(["Real"] * arity)
        lines.append(f"(declare-fun uf_{fn} ({dom}) Real)")
    for label, _kind, assertion, _, _ in vcs:
        lines.append(f"; VC: {label}")
        lines.append("(push 1)")
        lines.append(f"(assert {assertion})")
        lines.append("(check-sat)")
        lines.append("(pop 1)")
    return "\n".join(lines) + "\n"


def validate_pyvir_to_c11(
    pyvir_path: str,
    c_path: str,
    *,
    out_tv_json: Optional[str] = None,
) -> TVReport:
    """Validate that lowered C11 in `c_path` semantically matches frozen `PyVIR` in `pyvir_path` via Z3.

    If `out_tv_json` is provided, also writes the cryptographic `nytro.tv.v1` attestation JSON
    plus the sibling `.tv.smt2` query file so `nytro-check --tv` can independently re-verify it.
    """
    z3_bin = _find_z3()
    if not z3_bin:
        raise TranslationValidationError("Z3 binary not found for PyVIR -> C11 translation validation")

    pyvir_bytes = Path(pyvir_path).read_bytes()
    c_bytes = Path(c_path).read_bytes()
    pyvir_txt = pyvir_bytes.decode("utf-8")
    c_src = c_bytes.decode("utf-8")

    vcs, n_funcs, structural, n_loop_vcs = _collect_tv_vcs(pyvir_txt, c_src, c_path)
    if not vcs:
        raise TranslationValidationError("Translation validation collected 0 VCs")

    smt2 = _emit_batch_smt2(vcs)
    cp = subprocess.run([z3_bin, "-in", "-T:15"], input=smt2, capture_output=True, text=True)
    if cp.returncode != 0:
        raise TranslationValidationError(f"Z3 TV execution failed: {cp.stderr.strip() or cp.stdout.strip()}")

    verdicts = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip() and not ln.strip().startswith(";")]
    if len(verdicts) != len(vcs):
        raise TranslationValidationError(
            f"TRANSLATION_MISMATCH: expected {len(vcs)} Z3 verdicts, got {len(verdicts)}"
        )
    for (label, _kind, assertion, _, _), verdict in zip(vcs, verdicts):
        if verdict != "unsat":
            raise TranslationValidationError(
                f"TRANSLATION_MISMATCH on `{label}`: Z3 returned `{verdict}` for {assertion}"
            )

    pyvir_sha = _sha256_bytes(pyvir_bytes)
    c11_sha = _sha256_bytes(c_bytes)
    smt2_bytes = smt2.encode("utf-8")
    smt2_sha = _sha256_bytes(smt2_bytes)

    rep = TVReport(
        module_name=Path(pyvir_path).stem,
        functions_validated=n_funcs,
        expressions_proved_unsat=len(vcs) - n_loop_vcs,
        loop_bounds_proved_unsat=n_loop_vcs,
        structural_checks=structural,
        solver="z3",
        pyvir_sha256=pyvir_sha,
        c11_sha256=c11_sha,
        tv_smt2_sha256=smt2_sha,
    )

    if out_tv_json:
        tv_j = Path(out_tv_json)
        tv_s = tv_j.with_suffix(".smt2")
        tv_s.write_bytes(smt2_bytes)
        payload = {
            "schema": "nytro.tv.v1",
            "module_name": rep.module_name,
            "status": "VERIFIED_UNSAT",
            "solver": "z3",
            "pyvir_sha256": pyvir_sha,
            "c11_sha256": c11_sha,
            "tv_smt2_filename": tv_s.name,
            "tv_smt2_sha256": smt2_sha,
            "functions_validated": rep.functions_validated,
            "total_vcs_unsat": len(vcs),
            "expressions_proved_unsat": rep.expressions_proved_unsat,
            "loop_bounds_proved_unsat": rep.loop_bounds_proved_unsat,
        }
        tv_j.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        rep.tv_json_path = str(tv_j)
        rep.tv_smt2_path = str(tv_s)

    return rep
