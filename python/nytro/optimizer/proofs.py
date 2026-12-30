"""Build, extract, and replay independently checked scalar C11 kernels."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Dict, List

import nytro


_PARENTS = Path(__file__).resolve().parents
_ROOT = _PARENTS[3] if len(_PARENTS) > 3 else Path(__file__).resolve().parent
_KERNELS = Path(__file__).resolve().parent / "kernels"
_MAX_PROOF_FILE_BYTES = 32 * 1024 * 1024
_NAMES = ("opt_add", "opt_weighted", "opt_valid", "opt_match")
_LIMIT_S = 4_000_000_000_000_000_000
_LIMIT_X = 1_000_000_000


def _tool(name: str, env_name: str) -> str:
    value = os.environ.get(env_name)
    if value:
        return value
    try:
        return nytro._bin_path(name)
    except (FileNotFoundError, AttributeError) as exc:
        raise RuntimeError(f"required native tool {name!r} not found; set {env_name}") from exc


def _run(args: List[str], *, cwd: Path) -> str:
    proc = subprocess.run(
        args,
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=120,
    )
    if proc.returncode:
        raise RuntimeError(f"command failed ({proc.returncode}): {args!r}\n{proc.stdout}")
    return proc.stdout


def _sha(path: Path) -> str:
    st = path.stat()
    if st.st_size > _MAX_PROOF_FILE_BYTES:
        raise RuntimeError(f"proof artifact exceeds size limit ({_MAX_PROOF_FILE_BYTES} bytes): {path}")
    data = path.read_bytes()
    if len(data) > _MAX_PROOF_FILE_BYTES:
        raise RuntimeError(f"proof artifact exceeds size limit ({_MAX_PROOF_FILE_BYTES} bytes): {path}")
    return hashlib.sha256(data).hexdigest()


def _build_one(name: str, out: Path, nytro: str, checker: str, solver: str) -> Dict[str, str]:
    dest = out / name
    dest.mkdir(parents=True, exist_ok=True)
    source = _KERNELS / f"{name}.py"
    build_log = _run([nytro, "build", str(source), "--backend", "c", "--out-dir", str(dest)], cwd=dest)
    cert = dest / f"{name}.pyrcert"
    pyvir = dest / f"{name}.pyvir"
    smt = dest / f"{name}.smt2"
    if not all(p.is_file() for p in (cert, pyvir, smt)):
        raise RuntimeError(f"Nytro build omitted proof artifacts for {name}\n{build_log}")
    check_log = _run(
        [
            checker,
            str(cert),
            "--pyvir",
            str(pyvir),
            "--smt",
            str(smt),
            "--smt-solver",
            solver,
            "--require-external",
        ],
        cwd=dest,
    )
    if "witnesses_bound=true" not in check_log or "EXTERNAL_SMT OK:" not in check_log:
        raise RuntimeError(
            f"independent witness binding or external SMT replay missing for {name}\n{check_log}"
        )
    files = sorted(p for p in dest.iterdir() if p.is_file() and p.name != "proof-record.json")
    record = {
        "kernel": name,
        "build": build_log,
        "checker": check_log,
        "files": {p.name: _sha(p) for p in files},
    }
    (dest / "proof-record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def _function_body(name: str, out: Path) -> str:
    c_path = out / name / f"{name}_abi3.c"
    source = c_path.read_text(encoding="utf-8")
    symbol = f"nytro_fn_{name}_kernel"
    match = re.search(r"static int64_t\s+" + re.escape(symbol) + r"\s*\([^)]*\)\s*\{", source)
    if not match:
        raise RuntimeError(f"generated C scalar function not found: {symbol}")
    start = match.end() - 1
    depth = 0
    end = None
    for i in range(start, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end is None:
        raise RuntimeError(f"unterminated generated C scalar function: {symbol}")
    body = source[start + 1 : end - 1].strip()
    normalized = re.sub(r"\s+", "", body)
    expected = {
        "opt_add": "(void)s;(void)x;return((s)+(x));",
        "opt_weighted": "(void)s;(void)x;(void)y;return((s)+(((x)*(y))));",
        "opt_valid": "(void)x;(void)limit;if((((((x)>=(INT64_C(0))))&&(((x)<=(limit)))))!=0){returnINT64_C(1);}returnINT64_C(0);",
        "opt_match": "(void)x;(void)threshold;if((((x)>(threshold)))!=0){returnINT64_C(1);}returnINT64_C(0);",
    }
    if normalized != expected[name]:
        raise RuntimeError(f"generated C body shape drift for {name}: {body!r}")
    return body


def _header(out: Path) -> str:
    bodies = {name: _function_body(name, out) for name in _NAMES}
    return f"""/* Generated from Nytro C11 scalar bodies after witness binding and external SMT replay. */
#ifndef NYTRO_OPTIMIZER_PROVED_SCALARS_H
#define NYTRO_OPTIMIZER_PROVED_SCALARS_H
#include <stdint.h>

/* Preconditions: 0 <= s <= {_LIMIT_S}, 0 <= x <= {_LIMIT_X}. */
static inline long long opt_add(long long s, long long x) {{
{bodies["opt_add"]}
}}
/* Preconditions: 0 <= s <= {_LIMIT_S}, 0 <= x,y <= {_LIMIT_X}. */
static inline long long opt_weighted(long long s, long long x, long long y) {{
{bodies["opt_weighted"]}
}}
/* Preconditions: -{_LIMIT_X} <= x <= {_LIMIT_X}, 0 <= limit <= {_LIMIT_X}. */
static inline int opt_valid(long long x, long long limit) {{
{bodies["opt_valid"]}
}}
static inline int opt_match(long long x, long long threshold) {{
{bodies["opt_match"]}
}}
#endif
"""


def build_proofs(out: Path) -> str:
    """Build, independently check, archive and return the include-ready C11 aliases."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    nytro = _tool("nytro", "NYTRO_BIN")
    checker = _tool("nytro-check", "NYTRO_CHECK_BIN")
    solver = os.environ.get("NYTRO_SMT_SOLVER") or shutil.which("z3") or shutil.which("cvc5")
    if not solver:
        raise RuntimeError("external z3 or cvc5 required (set NYTRO_SMT_SOLVER)")
    records = [_build_one(name, out, nytro, checker, solver) for name in _NAMES]
    (out / "optimizer_proved_scalars.h").write_text(_header(out), encoding="utf-8")
    (out / "proof-index.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "solver": str(solver),
                "kernels": records,
                "aliases_sha256": _sha(out / "optimizer_proved_scalars.h"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return _header(out)


def replay(out: Path) -> bool:
    """Recheck archived hashes, witness binding and external SMT proofs; raise on failure."""
    out = Path(out).resolve()
    index = json.loads((out / "proof-index.json").read_text(encoding="utf-8"))
    if index.get("schema") != 1:
        raise RuntimeError("unsupported optimizer proof index")
    checker = _tool("nytro-check", "NYTRO_CHECK_BIN")
    solver = os.environ.get("NYTRO_SMT_SOLVER") or shutil.which("z3") or shutil.which("cvc5")
    if not solver:
        raise RuntimeError("external z3 or cvc5 required (set NYTRO_SMT_SOLVER)")
    by_name = {r.get("kernel"): r for r in index.get("kernels", []) if isinstance(r, dict)}
    for kernel in _NAMES:
        record = by_name.get(kernel)
        if not record:
            raise RuntimeError(f"proof index missing {kernel}")
        dest = out / kernel
        for filename, digest in record.get("files", {}).items():
            if (
                Path(filename).name != filename
                or not isinstance(digest, str)
                or not hmac.compare_digest(_sha(dest / filename), digest)
            ):
                raise RuntimeError(f"proof evidence modified: {kernel}/{filename}")
        log = _run(
            [
                checker,
                str(dest / f"{kernel}.pyrcert"),
                "--pyvir",
                str(dest / f"{kernel}.pyvir"),
                "--smt",
                str(dest / f"{kernel}.smt2"),
                "--smt-solver",
                str(solver),
                "--require-external",
            ],
            cwd=dest,
        )
        if "witnesses_bound=true" not in log or "EXTERNAL_SMT OK:" not in log:
            raise RuntimeError(f"proof replay failed for {kernel}\n{log}")
    expected = _header(out)
    actual = (out / "optimizer_proved_scalars.h").read_text(encoding="utf-8")
    expected_alias_sha = index.get("aliases_sha256")
    if (
        actual != expected
        or not isinstance(expected_alias_sha, str)
        or not hmac.compare_digest(_sha(out / "optimizer_proved_scalars.h"), expected_alias_sha)
    ):
        raise RuntimeError("generated scalar aliases do not match checked Nytro C bodies")
    return True
