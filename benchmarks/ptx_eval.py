"""Evaluate PTX emitted by the general CUDA backend on host arrays (test helper).

All threads run together as NumPy vectors. At every step the threads furthest behind in the program execute
one instruction, so threads that took different branches meet again where the branches join, and shuffles and
barriers see complete warps and blocks. The evaluator checks that they do.

Covers the instructions those kernels use and raises on anything else. Arithmetic follows the PTX ISA: round
to nearest even, subnormals kept, separate multiply and add. The driver may fuse a plain `mul` + `add`, so
results that depend on fusion still need a real GPU. Every access is checked for bounds and alignment.
"""

from __future__ import annotations

import re
import struct
from typing import Any, Dict, List

import numpy as np

_DTYPE = {
    "u8": "u1", "b16": "u2", "u16": "u2", "s32": "i4", "u32": "u4", "b32": "u4", "f32": "f4",
    "s64": "i8", "u64": "u8", "b64": "u8", "f64": "f8",
}
_REG = {"%f": "f4", "%fd": "f8", "%r": "u4", "%rd": "u8", "%rs": "u2", "%p": "?"}
_BINARY = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "and": np.bitwise_and, "or": np.bitwise_or,
    "xor": np.bitwise_xor, "min": np.fmin, "max": np.fmax,
}
_CMP = {"lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal, "eq": np.equal, "ne": np.not_equal}
_SHARED = 1 << 60


def embedded_ptx(path: str) -> str:
    """The first PTX module stored in a compiled Nytro extension."""
    with open(path, "rb") as f:
        chunk = next(c for c in f.read().split(b"\0") if b".entry" in c and b".version" in c)
    return chunk[chunk.index(b".version"):].decode()


def run_ptx(ptx: str, n: int, max_threads: int = 1 << 18, **args: Any) -> Dict[str, int]:
    """Run the module's entry over the grid `0..n-1`. Arrays are passed by source-level name.

    Returns the number of threads, and of instructions and global loads executed by the busiest thread.
    """
    head, body = ptx[ptx.index(".entry"):].split("{", 1)
    params: Dict[str, Any] = {"p_grid_start": 0, "p_grid_end": n, "p_grid_step": 1}
    mem: List[np.ndarray] = []
    for name, arg in args.items():
        if isinstance(arg, np.ndarray):
            assert arg.flags.c_contiguous
            mem.append(arg.reshape(-1).view(np.uint8))
            # Keep the host's alignment, which decides between the vector and the scalar path.
            params[f"p_buf_{name}"] = (len(mem) << 40) + arg.ctypes.data % 64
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
    for line in re.sub(r"//[^\n]*", "", body).splitlines():
        line = line.strip()
        if line.endswith(":"):
            labels[line[:-1]] = len(code)
        elif line.endswith(";") and not line.startswith("."):
            m = re.match(r"(?:@(!?)(%p\d+) )?([\w.]+)\s*(.*);$", line)
            assert m, line
            ops = [o.strip("[] ") for o in re.split(r",\s*(?![^{]*\})", m[4])] if m[4] else []
            code.append((m[1] == "!", m[2], m[3].split("."), ops))

    block = 256 if "coop_smem" in body else 1
    width = re.search(r"vec1d width=(\d+)", body)
    threads = n * 256 if block == 256 else -(-n // (int(width[1]) if width else 1))
    stats = {"threads": threads, "instructions": 0, "global_loads": 0}
    with np.errstate(all="ignore"):
        for first in range(0, threads, max_threads):
            ids = np.arange(first, min(first + max_threads, threads), dtype=np.uint32)
            steps, loads = _run(code, labels, params, mem, ids, block)
            stats["instructions"] = max(stats["instructions"], steps)
            stats["global_loads"] = max(stats["global_loads"], loads)
    return stats


def _run(code: List[Any], labels: Dict[str, int], params: Dict[str, Any], mem: List[np.ndarray], ids: np.ndarray, block: int) -> Any:
    n = len(ids)
    regs: Dict[str, np.ndarray] = {
        "%ctaid.x": ids // np.uint32(block), "%tid.x": ids % np.uint32(block), "%ntid.x": np.full(n, block, np.uint32),
    }
    shared = np.zeros((n // block, 256), np.uint8) if block > 1 else None
    pcs, steps, loads = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)

    def read(o: str, ty: str, who: Any) -> Any:
        dt = np.dtype(_DTYPE[ty])
        if o[0] == "%":
            v = regs[o][who]
            if v.dtype.itemsize == dt.itemsize:
                return v.view(dt)
            assert v.dtype.kind != "f" and dt.kind != "f", (o, ty)
            return v.astype(dt)
        if o[:2] in ("0f", "0d"):
            return dt.type(struct.unpack(">f" if o[1] == "f" else ">d", bytes.fromhex(o[2:]))[0])
        v = int(o.rstrip("U"), 0) & ((1 << 8 * dt.itemsize) - 1)
        return np.array(v, f"u{dt.itemsize}").view(dt)[()]

    def write(o: str, v: Any, who: Any) -> None:
        m = re.match(r"%[a-z]+", o)
        assert m, o
        dt = np.dtype(_REG[m[0]])
        reg = regs.setdefault(o, np.zeros(n, dt))
        v = np.asarray(v)
        if v.dtype != dt and v.dtype.itemsize == dt.itemsize:
            v = v.view(dt) if v.ndim else np.frombuffer(v.tobytes(), dt)[0]
        assert v.dtype.kind != "f" or v.dtype == dt, (o, v.dtype)
        reg[who] = v.astype(dt)

    def cells(addr: str, size: int, who: Any) -> Any:
        """Backing array and byte offsets for an access of `size` bytes per thread."""
        sym, _, off = addr.partition("+")
        base = np.full(len(who), _SHARED, np.uint64) if sym == "coop_smem" else regs[sym][who]
        at = base.astype(np.int64) + int(off or 0)
        assert (at % size == 0).all(), "misaligned"
        if at[0] >= _SHARED:
            assert shared is not None
            at = at - _SHARED
            assert ((at >= 0) & (at + size <= 256)).all(), "out of bounds"
            return shared.reshape(-1), at + (who // block) * 256
        buf = int(at[0] >> 40)
        at = at - int(params_base[buf])
        assert ((at >= 0) & (at + size <= mem[buf - 1].size)).all(), "out of bounds"
        return mem[buf - 1], at

    params_base = {int(v) >> 40: v for k, v in params.items() if k.startswith("p_buf_")}
    everyone = np.arange(n)
    live = n
    while live:
        pc = int(pcs.min())
        who = everyone if (pcs == pc).all() else np.nonzero(pcs == pc)[0]
        negate, pred, op, o = code[pc]
        pcs[who] += 1
        steps[who] += 1
        if pred:
            who = who[regs[pred][who] != negate]
            if not len(who):
                continue
        kind, ty = op[0], op[-1]
        if kind == "bra":
            pcs[who] = labels[o[0]]
        elif kind == "ret":
            pcs[who] = len(code)
            live -= len(who)
            if live:
                pcs[who] = np.iinfo(np.int64).max
        elif kind in ("bar", "shfl"):
            group = block if kind == "bar" else 32
            assert len(who) % group == 0 and (who.reshape(-1, group)[:, 0] % group == 0).all() and (
                np.diff(who.reshape(-1, group), axis=1) == 1
            ).all(), f"{kind} reached by part of a group"
            if kind == "shfl":
                src = read(o[1], "b32", who).reshape(-1, 32)
                write(o[0], src[:, np.arange(32) ^ int(o[2])].reshape(-1), who)
        elif kind == "mov" and "{" in o[0] + o[1]:
            pair = [x.strip("{} ") for x in (o[0] if "{" in o[0] else o[1]).split(",")]
            if "{" in o[0]:
                v = read(o[1], "b64", who)
                write(pair[0], v.astype(np.uint32), who)
                write(pair[1], (v >> np.uint64(32)).astype(np.uint32), who)
            else:
                lo, hi = (read(x, "b32", who).astype(np.uint64) for x in pair)
                write(o[0], lo | hi << np.uint64(32), who)
        elif kind == "mov" and o[1].startswith("coop_smem"):
            write(o[0], np.uint64(_SHARED + int(o[1].partition("+")[2] or 0)), who)
        elif kind == "mov":
            write(o[0], read(o[1], ty, who), who)
        elif kind == "ld" and op[1] == "param":
            write(o[0], np.dtype(_DTYPE[ty]).type(params[o[1]]), who)
        elif kind in ("ld", "st"):
            dsts, addr = (o[0], o[1]) if kind == "ld" else (o[1], o[0])
            names = [x.strip("{} ") for x in dsts.split(",")]
            dt = np.dtype(_DTYPE[ty])
            assert len(names) == (int(op[2][1:]) if op[2][0] == "v" else 1)
            data, at = cells(addr, dt.itemsize * len(names), who)
            view = np.ndarray((data.size // dt.itemsize,), dt, data.data) if data.ctypes.data % dt.itemsize == 0 else None
            assert view is not None, "host array must be aligned to its element size"
            if kind == "ld" and op[1] == "global":
                loads[who] += 1
            for k, name in enumerate(names):
                if kind == "ld":
                    write(name, _widen(view[at // dt.itemsize + k]), who)
                else:
                    view[at // dt.itemsize + k] = read(name, ty, who)
        elif kind == "cvt":
            write(o[0], read(o[1], ty, who).astype(_DTYPE[op[-2]]), who)
        elif kind == "setp":
            write(o[0], _CMP[op[1]](read(o[1], ty, who), read(o[2], ty, who)), who)
        elif kind == "selp":
            write(o[0], np.where(regs[o[3]][who], read(o[1], ty, who), read(o[2], ty, who)), who)
        elif kind == "testp" and op[1] == "finite":
            write(o[0], np.isfinite(read(o[1], ty, who)), who)
        elif ty == "pred":
            write(o[0], _BINARY[kind](regs[o[1]][who], regs[o[2]][who]), who)
        elif kind == "abs":
            write(o[0], np.abs(read(o[1], ty, who)), who)
        elif kind == "sqrt":
            write(o[0], np.sqrt(read(o[1], ty, who)), who)
        elif kind == "div" and ty[0] == "f":
            write(o[0], read(o[1], ty, who) / read(o[2], ty, who), who)
        elif kind == "div":
            a, b = read(o[1], ty, who), read(o[2], ty, who)
            assert np.all(a >= 0) and np.all(b > 0), "only non-negative integer division is covered"
            write(o[0], a // b, who)
        elif kind == "mad":
            write(o[0], read(o[1], ty, who) * read(o[2], ty, who) + read(o[3], ty, who), who)
        elif kind == "bfe":
            pos, size = np.uint32(int(o[2])), np.uint32((1 << int(o[3])) - 1)
            write(o[0], read(o[1], "u32", who) >> pos & size, who)
        elif kind in ("shl", "shr"):
            bits = 8 * np.dtype(_DTYPE[ty]).itemsize
            a, by = read(o[1], ty, who), np.asarray(read(o[2], "u32", who))
            fn = np.left_shift if kind == "shl" else np.right_shift
            full = a >> (bits - 1) if kind == "shr" else a * 0
            r = np.where(by < bits, fn(a, np.minimum(by, bits - 1).astype(a.dtype)), full if a.dtype.kind == "i" or kind == "shl" else a * 0)
            write(o[0], r.astype(a.dtype), who)
        else:
            assert kind != "min" and kind != "max" or ty[0] in "fsu", op
            write(o[0], _BINARY[kind](read(o[1], ty, who), read(o[2], ty, who)), who)
    return int(steps.max()), int(loads.max())


def _widen(v: np.ndarray) -> np.ndarray:
    """Sub-word loads are zero-extended into 32-bit registers."""
    return v.astype(np.uint32) if v.dtype.itemsize < 4 else v
