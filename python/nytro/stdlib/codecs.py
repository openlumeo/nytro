"""Pre-verified Security Parsers & Codecs (`nytro.stdlib.codecs`)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, List, Tuple as PyTuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    LocalArray,
    MutSlice,
    Slice,
    Tuple,
    decreases,
    ensures,
    i32,
    i64,
    invariant,
    local_array,
    requires,
    u32,
    u8,
    ushr,
    verified,
)


@lru_cache(maxsize=1)
def get_crc32() -> Any:
    @verified
    def stdlib_crc32(src: Slice[u8]) -> i64:
        requires(len(src) >= 1)
        requires(len(src) <= 100000000)
        ensures(result >= 0)
        tbl: LocalArray[i64, 256] = local_array(i64, 256)
        for i in range(0, 256):
            c: i64 = i
            for _ in range(0, 8):
                if (c & 1) != 0:
                    c = ushr(c, 1) ^ 3988292384
                else:
                    c = ushr(c, 1)
            tbl[i] = u32(c)
        crc: i64 = 4294967295
        for i in range(0, len(src)):
            idx: i64 = (crc ^ i64(src[i])) & 255
            crc = u32(ushr(crc, 8) ^ tbl[idx])
        return u32(crc ^ 4294967295)

    return stdlib_crc32


@lru_cache(maxsize=1)
def get_adler32() -> Any:
    @verified
    def stdlib_adler32(src: Slice[u8]) -> i64:
        requires(len(src) >= 1)
        requires(len(src) <= 100000000)
        ensures(result >= 0)
        s1: i64 = 1
        s2: i64 = 0
        for i in range(0, len(src)):
            s1 = (s1 + i64(src[i])) % 65521
            s2 = (s2 + s1) % 65521
        return u32((s2 << 16) | s1)

    return stdlib_adler32


@lru_cache(maxsize=1)
def get_validate_utf8() -> Any:
    @verified
    def stdlib_validate_utf8(src: Slice[u8]) -> Tuple[i64, i64]:
        requires(len(src) >= 1)
        requires(len(src) <= 100000000)
        n: i64 = len(src)
        pos: i64 = 0
        cps: i64 = 0
        while pos < n:
            invariant(pos >= 0)
            invariant(pos <= n)
            invariant(cps >= 0)
            invariant(cps <= pos)
            decreases(n - pos)
            b0: i64 = i64(src[pos])
            if b0 < 128:
                pos += 1
                cps += 1
            elif b0 >= 194 and b0 <= 223:
                if pos + 1 >= n:
                    return -1, pos
                b1: i64 = i64(src[pos + 1])
                if (b1 & 192) != 128:
                    return -1, pos
                pos += 2
                cps += 1
            elif b0 >= 224 and b0 <= 239:
                if pos + 2 >= n:
                    return -1, pos
                b1 = i64(src[pos + 1])
                b2: i64 = i64(src[pos + 2])
                if (b1 & 192) != 128 or (b2 & 192) != 128:
                    return -1, pos
                if (b0 == 224 and b1 < 160) or (b0 == 237 and b1 >= 160):
                    return -1, pos
                pos += 3
                cps += 1
            elif b0 >= 240 and b0 <= 244:
                if pos + 3 >= n:
                    return -1, pos
                b1 = i64(src[pos + 1])
                b2 = i64(src[pos + 2])
                b3: i64 = i64(src[pos + 3])
                if (b1 & 192) != 128 or (b2 & 192) != 128 or (b3 & 192) != 128:
                    return -1, pos
                if (b0 == 240 and b1 < 144) or (b0 == 244 and b1 > 143):
                    return -1, pos
                pos += 4
                cps += 1
            else:
                return -1, pos
        return cps, pos

    return stdlib_validate_utf8


@lru_cache(maxsize=1)
def get_tokenize_json() -> Any:
    @verified
    def stdlib_tokenize_json(
        src: Slice[u8],
        tok_types: MutSlice[u8],
        tok_starts: MutSlice[i32],
        tok_lens: MutSlice[i32],
    ) -> Tuple[i64, i64]:
        requires(len(src) >= 1)
        requires(len(src) <= 10000000)
        requires(len(tok_types) >= 1)
        requires(len(tok_starts) == len(tok_types))
        requires(len(tok_lens) == len(tok_types))
        cls: LocalArray[u8, 256] = local_array(u8, 256)
        cls[32] = u8(1)
        cls[9] = u8(1)
        cls[10] = u8(1)
        cls[13] = u8(1)
        cls[123] = u8(2)
        cls[125] = u8(2)
        cls[91] = u8(2)
        cls[93] = u8(2)
        cls[58] = u8(2)
        cls[44] = u8(2)
        n: i64 = len(src)
        max_toks: i64 = len(tok_types)
        pos: i64 = 0
        ntoks: i64 = 0
        while pos < n:
            invariant(pos >= 0)
            invariant(pos <= n)
            invariant(ntoks >= 0)
            invariant(ntoks <= max_toks)
            decreases(n - pos)
            b: i64 = i64(src[pos])
            c: i64 = i64(cls[b & 255])
            if c == 1:
                pos += 1
                continue
            if ntoks >= max_toks:
                return ntoks, -1
            if c == 2:
                tok_types[ntoks] = u8(1)
                tok_starts[ntoks] = i32(pos)
                tok_lens[ntoks] = i32(1)
                ntoks += 1
                pos += 1
            elif b == 34:
                st: i64 = pos
                pos += 1
                closed: i64 = 0
                while pos < n:
                    invariant(pos >= 0)
                    invariant(pos <= n)
                    decreases(n - pos)
                    ch: i64 = i64(src[pos])
                    if ch == 92:
                        if pos + 1 >= n:
                            return ntoks, -1
                        pos += 2
                    elif ch == 34:
                        pos += 1
                        closed = 1
                        break
                    elif ch < 32:
                        return ntoks, -1
                    else:
                        pos += 1
                if closed == 0:
                    return ntoks, -1
                tok_types[ntoks] = u8(7)
                tok_starts[ntoks] = i32(st)
                tok_lens[ntoks] = i32(pos - st)
                ntoks += 1
            else:
                st2: i64 = pos
                pos += 1
                while pos < n:
                    invariant(pos >= 0)
                    invariant(pos <= n)
                    decreases(n - pos)
                    ch2: i64 = i64(src[pos])
                    if i64(cls[ch2 & 255]) != 0 or ch2 == 34:
                        break
                    pos += 1
                tok_types[ntoks] = u8(8)
                tok_starts[ntoks] = i32(st2)
                tok_lens[ntoks] = i32(pos - st2)
                ntoks += 1
        return ntoks, 0

    return stdlib_tokenize_json


def crc32(data: Any) -> int:
    if np is not None:
        buf = (
            np.frombuffer(data, dtype=np.uint8)
            if isinstance(data, (bytes, bytearray, memoryview))
            else np.ascontiguousarray(data, dtype=np.uint8).ravel()
        )
        if buf.size == 0:
            return 0
        return int(get_crc32()(buf))
    mv = memoryview(data).cast("B")
    if len(mv) == 0:
        return 0
    return int(get_crc32()(mv))


def adler32(data: Any) -> int:
    """RFC 1950 Adler-32 checksum (100% bit-exact with `zlib.adler32`, multi-arch SIMD lowered)."""
    if np is not None:
        buf = (
            np.frombuffer(data, dtype=np.uint8)
            if isinstance(data, (bytes, bytearray, memoryview))
            else np.ascontiguousarray(data, dtype=np.uint8).ravel()
        )
        if buf.size == 0:
            return 1
        return int(get_adler32()(buf))
    mv = memoryview(data).cast("B")
    if len(mv) == 0:
        return 1
    return int(get_adler32()(mv))


def validate_utf8(data: bytes | np.ndarray) -> PyTuple[int, int]:
    buf = np.frombuffer(data, dtype=np.uint8) if isinstance(data, (bytes, bytearray, memoryview)) else np.ascontiguousarray(data, dtype=np.uint8)
    if buf.size == 0:
        return 0, 0
    return get_validate_utf8()(buf)


def tokenize_json(data: bytes) -> List[str]:
    buf = np.frombuffer(data, dtype=np.uint8)
    if buf.size == 0:
        return []
    cap = buf.size + 1
    tt = np.zeros(cap, dtype=np.uint8)
    ts = np.zeros(cap, dtype=np.int32)
    tl = np.zeros(cap, dtype=np.int32)
    ntoks, status = get_tokenize_json()(buf, tt, ts, tl)
    if status != 0:
        raise ValueError("Invalid RFC 8259 JSON syntax")
    return [data[int(ts[i]) : int(ts[i]) + int(tl[i])].decode("utf-8") for i in range(ntoks)]
