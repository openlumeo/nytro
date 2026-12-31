"""Evaluate PTX emitted by the general CUDA backend, one thread at a time, on host arrays (test helper).

Covers the instructions those kernels use and raises on anything else. Arithmetic follows the PTX ISA:
round to nearest even, subnormals kept, separate multiply and add. The driver may fuse a plain
`mul` + `add`, so results that depend on fusion still need a real GPU. Every access is bounds-checked.
"""

from __future__ import annotations

import ctypes
import math
import operator
import re
import struct
from typing import Any, Dict, List

import numpy as np

_CMP = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge, "eq": operator.eq, "ne": operator.ne}
_MEM = {"u8": "u1", "s32": "i4", "u32": "u4", "f32": "f4", "s64": "i8", "u64": "u8", "f64": "f8"}


def _wrap(v: Any, ty: str) -> Any:
    """`v` as a value of PTX type `ty`."""
    if ty == "f32":
        return ctypes.c_float(v).value
    if ty == "f64":
        return float(v)
    bits = int(ty[1:])
    v = int(v) & ((1 << bits) - 1)
    return v - (1 << bits) if ty[0] == "s" and v >> (bits - 1) else v


def _div(a: float, b: float) -> float:
    return a / b if b else (math.nan if a == 0 or a != a else math.copysign(math.inf, a) * math.copysign(1.0, b))


def embedded_ptx(path: str) -> str:
    """The first PTX module stored in a compiled Nytro extension."""
    with open(path, "rb") as f:
        chunk = next(c for c in f.read().split(b"\0") if b".entry" in c and b".version" in c)
    return chunk[chunk.index(b".version"):].decode()


def run_ptx(ptx: str, n_threads: int, **args: Any) -> None:
    """Run the module's entry for grid points `0..n_threads-1`. Arrays are passed by source-level name."""
    head, body = ptx[ptx.index(".entry"):].split("{", 1)
    params: Dict[str, Any] = {"p_grid_start": 0, "p_grid_end": n_threads, "p_grid_step": 1}
    mem: List[np.ndarray] = []
    for name, arg in args.items():
        if isinstance(arg, np.ndarray):
            assert arg.flags.c_contiguous
            mem.append(arg.reshape(-1).view(np.uint8))
            params[f"p_buf_{name}"] = len(mem) << 40
            params[f"p_len_{name}"] = arg.size
            params.update({f"p_d{i}_{name}": d for i, d in enumerate(arg.shape)})
            if arg.ndim == 2:
                params[f"p_rows_{name}"], params[f"p_cols_{name}"] = arg.shape
        else:
            params[f"p_sc_{name}"] = arg
    missing = [p for p in re.findall(r"\.param \.\w+ (\w+)", head) if p not in params]
    assert not missing, missing

    code: List[Any] = []
    labels: Dict[str, int] = {}
    for line in body.splitlines():
        line = line.strip()
        if line.endswith(":"):
            labels[line[:-1]] = len(code)
        elif line.endswith(";") and not line.startswith("."):
            m = re.match(r"(?:@(!?)(%p\d+) )?([\w.]+)\s*(.*);$", line)
            assert m, line
            ops = [o.strip("[] ") for o in m[4].split(",")] if m[4] else []
            code.append((m[1] == "!", m[2], m[3].split("."), ops))

    for thread in range(n_threads):
        regs: Dict[str, Any] = {"%ctaid.x": thread, "%ntid.x": 1, "%tid.x": 0}

        def val(o: str, ty: str) -> Any:
            if o[0] == "%":
                return _wrap(regs[o], ty)
            if o[:2] in ("0f", "0d"):
                return struct.unpack(">f" if o[1] == "f" else ">d", bytes.fromhex(o[2:]))[0]
            return _wrap(int(o), ty)

        def cell(addr: str, ty: str) -> Any:
            buf, off = divmod(int(regs[addr]), 1 << 40)
            dt = np.dtype(_MEM[ty])
            assert buf >= 1 and off + dt.itemsize <= mem[buf - 1].size and off % dt.itemsize == 0, "out of bounds"
            return mem[buf - 1][off:off + dt.itemsize].view(dt)

        pc = 0
        while True:
            negate, pred, op, o = code[pc]
            pc += 1
            if pred and bool(regs[pred]) == negate:
                continue
            kind, ty = op[0], op[-1]
            if kind == "bra":
                pc = labels[o[0]]
            elif kind == "ret":
                break
            elif kind == "mov":
                if ty == "b32" and o[0][:2] == "%f":
                    regs[o[0]] = struct.unpack("f", struct.pack("I", val(o[1], "u32")))[0]
                elif ty == "b32" and o[1][:2] == "%f":
                    regs[o[0]] = struct.unpack("I", struct.pack("f", regs[o[1]]))[0]
                else:
                    regs[o[0]] = val(o[1], ty)
            elif kind == "ld":
                regs[o[0]] = _wrap(params[o[1]], ty) if op[1] == "param" else cell(o[1], ty)[0].item()
            elif kind == "st":
                cell(o[0], ty)[0] = val(o[1], ty)
            elif kind == "cvt":
                regs[o[0]] = _wrap(val(o[1], ty), op[-2])
            elif kind == "setp":
                regs[o[0]] = _CMP[op[1]](val(o[1], ty), val(o[2], ty))
            elif kind == "selp":
                regs[o[0]] = val(o[1] if regs[o[3]] else o[2], ty)
            elif kind == "testp" and op[1] == "finite":
                regs[o[0]] = math.isfinite(val(o[1], ty))
            elif kind == "sqrt":
                regs[o[0]] = _wrap(math.sqrt(val(o[1], ty)), ty)
            elif kind == "mad":
                regs[o[0]] = _wrap(val(o[1], ty) * val(o[2], ty) + val(o[3], ty), ty)
            elif kind in ("shl", "shr"):
                n = min(val(o[2], "u32"), int(ty[1:]))
                regs[o[0]] = _wrap(val(o[1], ty) << n if kind == "shl" else val(o[1], ty) >> n, ty)
            else:
                fn = {
                    "add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": _div,
                    "and": operator.and_, "or": operator.or_,
                }[kind]
                regs[o[0]] = _wrap(fn(val(o[1], ty), val(o[2], ty)), ty)
