"""Pre-verified Security Parsers & Codecs (`nytro.stdlib.codecs`)."""

from __future__ import annotations

import array
from functools import lru_cache
from typing import Any, List, Optional, Tuple as PyTuple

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
    u64,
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
def get_crc32_seeded() -> Any:
    @verified
    def stdlib_crc32_seeded(src: Slice[u8], init_crc: i64) -> i64:
        requires(len(src) >= 1)
        requires(len(src) <= 100000000)
        requires(init_crc >= 0)
        requires(init_crc <= 4294967295)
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
        crc: i64 = u32(init_crc ^ 4294967295)
        for i in range(0, len(src)):
            idx: i64 = (crc ^ i64(src[i])) & 255
            crc = u32(ushr(crc, 8) ^ tbl[idx])
        return u32(crc ^ 4294967295)

    return stdlib_crc32_seeded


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
def get_adler32_seeded() -> Any:
    @verified
    def stdlib_adler32_seeded(src: Slice[u8], init_adler: i64) -> i64:
        requires(len(src) >= 1)
        requires(len(src) <= 100000000)
        requires(init_adler >= 0)
        requires(init_adler <= 4294967295)
        ensures(result >= 0)
        s1: i64 = (init_adler & 65535) % 65521
        s2: i64 = (ushr(init_adler, 16) & 65535) % 65521
        for i in range(0, len(src)):
            s1 = (s1 + i64(src[i])) % 65521
            s2 = (s2 + s1) % 65521
        return u32((s2 << 16) | s1)

    return stdlib_adler32_seeded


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
            if pos + 32 <= n:
                o0: u8 = src[pos] | src[pos + 1] | src[pos + 2] | src[pos + 3] | src[pos + 4] | src[pos + 5] | src[pos + 6] | src[pos + 7]
                o1: u8 = src[pos + 8] | src[pos + 9] | src[pos + 10] | src[pos + 11] | src[pos + 12] | src[pos + 13] | src[pos + 14] | src[pos + 15]
                o2: u8 = src[pos + 16] | src[pos + 17] | src[pos + 18] | src[pos + 19] | src[pos + 20] | src[pos + 21] | src[pos + 22] | src[pos + 23]
                o3: u8 = src[pos + 24] | src[pos + 25] | src[pos + 26] | src[pos + 27] | src[pos + 28] | src[pos + 29] | src[pos + 30] | src[pos + 31]
                if ((o0 | o1 | o2 | o3) & u8(128)) == u8(0):
                    pos += 32
                    cps += 32
                    continue
            if pos + 16 <= n:
                ored16: u8 = (
                    src[pos] | src[pos + 1] | src[pos + 2] | src[pos + 3]
                    | src[pos + 4] | src[pos + 5] | src[pos + 6] | src[pos + 7]
                    | src[pos + 8] | src[pos + 9] | src[pos + 10] | src[pos + 11]
                    | src[pos + 12] | src[pos + 13] | src[pos + 14] | src[pos + 15]
                )
                if (ored16 & u8(128)) == u8(0):
                    pos += 16
                    cps += 16
                    continue
            if pos + 8 <= n:
                ored8: u8 = (
                    src[pos] | src[pos + 1] | src[pos + 2] | src[pos + 3]
                    | src[pos + 4] | src[pos + 5] | src[pos + 6] | src[pos + 7]
                )
                if (ored8 & u8(128)) == u8(0):
                    pos += 8
                    cps += 8
                    continue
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


def crc32(data: Any, seed: int = 0) -> int:
    """IEEE 802.3 CRC-32 with optional chaining `seed` (100% bit-exact with `zlib.crc32(data, seed)`)."""
    seed_u32 = int(seed) & 0xFFFFFFFF
    if np is not None:
        buf = (
            np.frombuffer(data, dtype=np.uint8)
            if isinstance(data, (bytes, bytearray, memoryview))
            else np.ascontiguousarray(data, dtype=np.uint8).ravel()
        )
        if buf.size == 0:
            return seed_u32
        if seed_u32 == 0:
            return int(get_crc32()(buf))
        return int(get_crc32_seeded()(buf, seed_u32))
    mv = memoryview(data).cast("B")
    if len(mv) == 0:
        return seed_u32
    if seed_u32 == 0:
        return int(get_crc32()(mv))
    return int(get_crc32_seeded()(mv, seed_u32))


def adler32(data: Any, seed: int = 1) -> int:
    """RFC 1950 Adler-32 checksum with optional chaining `seed` (100% bit-exact with `zlib.adler32(data, seed)`)."""
    seed_u32 = int(seed) & 0xFFFFFFFF
    if np is not None:
        buf = (
            np.frombuffer(data, dtype=np.uint8)
            if isinstance(data, (bytes, bytearray, memoryview))
            else np.ascontiguousarray(data, dtype=np.uint8).ravel()
        )
        if buf.size == 0:
            return seed_u32
        if seed_u32 == 1:
            return int(get_adler32()(buf))
        return int(get_adler32_seeded()(buf, seed_u32))
    mv = memoryview(data).cast("B")
    if len(mv) == 0:
        return seed_u32
    if seed_u32 == 1:
        return int(get_adler32()(mv))
    return int(get_adler32_seeded()(mv, seed_u32))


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


@lru_cache(maxsize=1)
def get_sha256() -> Any:
    @verified
    def stdlib_sha256(src: Slice[u8], out: MutSlice[u8]) -> i64:
        requires(len(src) >= 0)
        requires(len(src) <= 1000000000)
        requires(len(out) == 32)
        ensures(result >= 1)
        k: LocalArray[i64, 64] = local_array(i64, 64)
        k[0] = 0x428A2F98
        k[1] = 0x71374491
        k[2] = 0xB5C0FBCF
        k[3] = 0xE9B5DBA5
        k[4] = 0x3956C25B
        k[5] = 0x59F111F1
        k[6] = 0x923F82A4
        k[7] = 0xAB1C5ED5
        k[8] = 0xD807AA98
        k[9] = 0x12835B01
        k[10] = 0x243185BE
        k[11] = 0x550C7DC3
        k[12] = 0x72BE5D74
        k[13] = 0x80DEB1FE
        k[14] = 0x9BDC06A7
        k[15] = 0xC19BF174
        k[16] = 0xE49B69C1
        k[17] = 0xEFBE4786
        k[18] = 0x0FC19DC6
        k[19] = 0x240CA1CC
        k[20] = 0x2DE92C6F
        k[21] = 0x4A7484AA
        k[22] = 0x5CB0A9DC
        k[23] = 0x76F988DA
        k[24] = 0x983E5152
        k[25] = 0xA831C66D
        k[26] = 0xB00327C8
        k[27] = 0xBF597FC7
        k[28] = 0xC6E00BF3
        k[29] = 0xD5A79147
        k[30] = 0x06CA6351
        k[31] = 0x14292967
        k[32] = 0x27B70A85
        k[33] = 0x2E1B2138
        k[34] = 0x4D2C6DFC
        k[35] = 0x53380D13
        k[36] = 0x650A7354
        k[37] = 0x766A0ABB
        k[38] = 0x81C2C92E
        k[39] = 0x92722C85
        k[40] = 0xA2BFE8A1
        k[41] = 0xA81A664B
        k[42] = 0xC24B8B70
        k[43] = 0xC76C51A3
        k[44] = 0xD192E819
        k[45] = 0xD6990624
        k[46] = 0xF40E3585
        k[47] = 0x106AA070
        k[48] = 0x19A4C116
        k[49] = 0x1E376C08
        k[50] = 0x2748774C
        k[51] = 0x34B0BCB5
        k[52] = 0x391C0CB3
        k[53] = 0x4ED8AA4A
        k[54] = 0x5B9CCA4F
        k[55] = 0x682E6FF3
        k[56] = 0x748F82EE
        k[57] = 0x78A5636F
        k[58] = 0x84C87814
        k[59] = 0x8CC70208
        k[60] = 0x90BEFFFA
        k[61] = 0xA4506CEB
        k[62] = 0xBEF9A3F7
        k[63] = 0xC67178F2

        st: LocalArray[i64, 8] = local_array(i64, 8)
        st[0] = 0x6A09E667
        st[1] = 0xBB67AE85
        st[2] = 0x3C6EF372
        st[3] = 0xA54FF53A
        st[4] = 0x510E527F
        st[5] = 0x9B05688C
        st[6] = 0x1F83D9AB
        st[7] = 0x5BE0CD19

        w: LocalArray[i64, 64] = local_array(i64, 64)
        n: i64 = len(src)
        full_blocks: i64 = n // 64
        for blk in range(0, full_blocks):
            base_b: i64 = blk * 64
            if base_b >= 0 and base_b + 64 <= n:
                for i in range(0, 16):
                    off: i64 = base_b + i * 4
                    if off >= 0 and off + 4 <= n:
                        b0: i64 = i64(src[off]) << 24
                        b1: i64 = i64(src[off + 1]) << 16
                        b2: i64 = i64(src[off + 2]) << 8
                        b3: i64 = i64(src[off + 3])
                        w[i] = u32(b0 | b1 | b2 | b3)
                for i in range(16, 64):
                    w15: i64 = w[i - 15] & 4294967295
                    s0: i64 = u32((ushr(w15, 7) | (w15 << 25)) ^ (ushr(w15, 18) | (w15 << 14)) ^ ushr(w15, 3))
                    w2: i64 = w[i - 2] & 4294967295
                    s1: i64 = u32((ushr(w2, 17) | (w2 << 15)) ^ (ushr(w2, 19) | (w2 << 13)) ^ ushr(w2, 10))
                    w[i] = u32((w[i - 16] & 4294967295) + s0 + (w[i - 7] & 4294967295) + s1)
                a: i64 = st[0] & 4294967295
                b: i64 = st[1] & 4294967295
                c: i64 = st[2] & 4294967295
                d: i64 = st[3] & 4294967295
                e: i64 = st[4] & 4294967295
                f: i64 = st[5] & 4294967295
                g: i64 = st[6] & 4294967295
                h: i64 = st[7] & 4294967295
                for i in range(0, 64):
                    S1: i64 = u32((ushr(e, 6) | (e << 26)) ^ (ushr(e, 11) | (e << 21)) ^ (ushr(e, 25) | (e << 7)))
                    ch: i64 = u32((e & f) ^ ((e ^ 4294967295) & g))
                    t1: i64 = u32(h + S1 + ch + (k[i] & 4294967295) + (w[i] & 4294967295))
                    S0: i64 = u32((ushr(a, 2) | (a << 30)) ^ (ushr(a, 13) | (a << 19)) ^ (ushr(a, 22) | (a << 10)))
                    maj: i64 = u32((a & b) ^ (a & c) ^ (b & c))
                    t2: i64 = u32(S0 + maj)
                    h = g
                    g = f
                    f = e
                    e = u32(d + t1)
                    d = c
                    c = b
                    b = a
                    a = u32(t1 + t2)
                st[0] = u32((st[0] & 4294967295) + a)
                st[1] = u32((st[1] & 4294967295) + b)
                st[2] = u32((st[2] & 4294967295) + c)
                st[3] = u32((st[3] & 4294967295) + d)
                st[4] = u32((st[4] & 4294967295) + e)
                st[5] = u32((st[5] & 4294967295) + f)
                st[6] = u32((st[6] & 4294967295) + g)
                st[7] = u32((st[7] & 4294967295) + h)

        tail: LocalArray[u8, 128] = local_array(u8, 128)
        base_off: i64 = full_blocks * 64
        rem: i64 = n - base_off
        if rem >= 0 and rem <= 63 and base_off >= 0 and base_off + rem <= n:
            for j in range(0, rem):
                tail[j] = src[base_off + j]
            tail[rem] = u8(0x80)
        tail_blocks: i64 = 1
        if rem >= 56:
            tail_blocks = 2
        bit_len: i64 = n * 8
        len_off: i64 = tail_blocks * 64 - 8
        tail[len_off] = u8(ushr(bit_len, 56) & 255)
        tail[len_off + 1] = u8(ushr(bit_len, 48) & 255)
        tail[len_off + 2] = u8(ushr(bit_len, 40) & 255)
        tail[len_off + 3] = u8(ushr(bit_len, 32) & 255)
        tail[len_off + 4] = u8(ushr(bit_len, 24) & 255)
        tail[len_off + 5] = u8(ushr(bit_len, 16) & 255)
        tail[len_off + 6] = u8(ushr(bit_len, 8) & 255)
        tail[len_off + 7] = u8(bit_len & 255)

        for tb in range(0, tail_blocks):
            for i in range(0, 16):
                off: i64 = tb * 64 + i * 4
                b0: i64 = i64(tail[off]) << 24
                b1: i64 = i64(tail[off + 1]) << 16
                b2: i64 = i64(tail[off + 2]) << 8
                b3: i64 = i64(tail[off + 3])
                w[i] = u32(b0 | b1 | b2 | b3)
            for i in range(16, 64):
                w15: i64 = w[i - 15] & 4294967295
                s0: i64 = u32((ushr(w15, 7) | (w15 << 25)) ^ (ushr(w15, 18) | (w15 << 14)) ^ ushr(w15, 3))
                w2: i64 = w[i - 2] & 4294967295
                s1: i64 = u32((ushr(w2, 17) | (w2 << 15)) ^ (ushr(w2, 19) | (w2 << 13)) ^ ushr(w2, 10))
                w[i] = u32((w[i - 16] & 4294967295) + s0 + (w[i - 7] & 4294967295) + s1)
            a: i64 = st[0] & 4294967295
            b: i64 = st[1] & 4294967295
            c: i64 = st[2] & 4294967295
            d: i64 = st[3] & 4294967295
            e: i64 = st[4] & 4294967295
            f: i64 = st[5] & 4294967295
            g: i64 = st[6] & 4294967295
            h: i64 = st[7] & 4294967295
            for i in range(0, 64):
                S1: i64 = u32((ushr(e, 6) | (e << 26)) ^ (ushr(e, 11) | (e << 21)) ^ (ushr(e, 25) | (e << 7)))
                ch: i64 = u32((e & f) ^ ((e ^ 4294967295) & g))
                t1: i64 = u32(h + S1 + ch + (k[i] & 4294967295) + (w[i] & 4294967295))
                S0: i64 = u32((ushr(a, 2) | (a << 30)) ^ (ushr(a, 13) | (a << 19)) ^ (ushr(a, 22) | (a << 10)))
                maj: i64 = u32((a & b) ^ (a & c) ^ (b & c))
                t2: i64 = u32(S0 + maj)
                h = g
                g = f
                f = e
                e = u32(d + t1)
                d = c
                c = b
                b = a
                a = u32(t1 + t2)
            st[0] = u32((st[0] & 4294967295) + a)
            st[1] = u32((st[1] & 4294967295) + b)
            st[2] = u32((st[2] & 4294967295) + c)
            st[3] = u32((st[3] & 4294967295) + d)
            st[4] = u32((st[4] & 4294967295) + e)
            st[5] = u32((st[5] & 4294967295) + f)
            st[6] = u32((st[6] & 4294967295) + g)
            st[7] = u32((st[7] & 4294967295) + h)

        for i in range(0, 8):
            sv: i64 = st[i] & 4294967295
            out[i * 4] = u8(ushr(sv, 24) & 255)
            out[i * 4 + 1] = u8(ushr(sv, 16) & 255)
            out[i * 4 + 2] = u8(ushr(sv, 8) & 255)
            out[i * 4 + 3] = u8(sv & 255)
        return 32

    return stdlib_sha256


@lru_cache(maxsize=1)
def get_chained_block_hash_sha256_i32() -> Any:
    @verified
    def stdlib_chained_block_hash_sha256_i32(
        tokens: Slice[i32],
        block_size: i64,
        num_blocks: i64,
        seed: Slice[u8],
        out: MutSlice[u8],
    ) -> i64:
        requires(block_size >= 1)
        requires(block_size <= 65536)
        requires(num_blocks >= 1)
        requires(num_blocks <= 1048576)
        requires(len(tokens) >= 1)
        requires(len(tokens) <= 100000000)
        requires(len(seed) == 32)
        requires(len(out) == num_blocks * 32)
        ensures(result >= 1)

        k: LocalArray[i64, 64] = local_array(i64, 64)
        k[0] = 0x428A2F98
        k[1] = 0x71374491
        k[2] = 0xB5C0FBCF
        k[3] = 0xE9B5DBA5
        k[4] = 0x3956C25B
        k[5] = 0x59F111F1
        k[6] = 0x923F82A4
        k[7] = 0xAB1C5ED5
        k[8] = 0xD807AA98
        k[9] = 0x12835B01
        k[10] = 0x243185BE
        k[11] = 0x550C7DC3
        k[12] = 0x72BE5D74
        k[13] = 0x80DEB1FE
        k[14] = 0x9BDC06A7
        k[15] = 0xC19BF174
        k[16] = 0xE49B69C1
        k[17] = 0xEFBE4786
        k[18] = 0x0FC19DC6
        k[19] = 0x240CA1CC
        k[20] = 0x2DE92C6F
        k[21] = 0x4A7484AA
        k[22] = 0x5CB0A9DC
        k[23] = 0x76F988DA
        k[24] = 0x983E5152
        k[25] = 0xA831C66D
        k[26] = 0xB00327C8
        k[27] = 0xBF597FC7
        k[28] = 0xC6E00BF3
        k[29] = 0xD5A79147
        k[30] = 0x06CA6351
        k[31] = 0x14292967
        k[32] = 0x27B70A85
        k[33] = 0x2E1B2138
        k[34] = 0x4D2C6DFC
        k[35] = 0x53380D13
        k[36] = 0x650A7354
        k[37] = 0x766A0ABB
        k[38] = 0x81C2C92E
        k[39] = 0x92722C85
        k[40] = 0xA2BFE8A1
        k[41] = 0xA81A664B
        k[42] = 0xC24B8B70
        k[43] = 0xC76C51A3
        k[44] = 0xD192E819
        k[45] = 0xD6990624
        k[46] = 0xF40E3585
        k[47] = 0x106AA070
        k[48] = 0x19A4C116
        k[49] = 0x1E376C08
        k[50] = 0x2748774C
        k[51] = 0x34B0BCB5
        k[52] = 0x391C0CB3
        k[53] = 0x4ED8AA4A
        k[54] = 0x5B9CCA4F
        k[55] = 0x682E6FF3
        k[56] = 0x748F82EE
        k[57] = 0x78A5636F
        k[58] = 0x84C87814
        k[59] = 0x8CC70208
        k[60] = 0x90BEFFFA
        k[61] = 0xA4506CEB
        k[62] = 0xBEF9A3F7
        k[63] = 0xC67178F2

        st: LocalArray[i64, 8] = local_array(i64, 8)
        w: LocalArray[i64, 64] = local_array(i64, 64)
        blk_buf: LocalArray[u8, 128] = local_array(u8, 128)
        prev: LocalArray[u8, 32] = local_array(u8, 32)
        for j in range(0, 32):
            prev[j] = seed[j]

        n_toks: i64 = len(tokens)
        tok_pos: i64 = 0
        msg_len: i64 = 32 + block_size * 4
        bit_len: i64 = msg_len * 8
        rem_pos: i64 = ((8 + block_size) & 15) * 4
        tail_blocks: i64 = 1
        if rem_pos >= 56:
            tail_blocks = 2
        len_off: i64 = tail_blocks * 64 - 8

        for blk_id in range(0, num_blocks):
            st[0] = 0x6A09E667
            st[1] = 0xBB67AE85
            st[2] = 0x3C6EF372
            st[3] = 0xA54FF53A
            st[4] = 0x510E527F
            st[5] = 0x9B05688C
            st[6] = 0x1F83D9AB
            st[7] = 0x5BE0CD19

            for j in range(0, 32):
                blk_buf[j] = prev[j]

            for t in range(0, block_size):
                tv: i64 = 0
                if tok_pos >= 0 and tok_pos < n_toks:
                    tv = u32(i64(tokens[tok_pos]))
                tok_pos += 1
                pos_w: i64 = (8 + t) & 15
                pos_b: i64 = pos_w * 4
                blk_buf[pos_b] = u8(tv & 255)
                blk_buf[pos_b + 1] = u8(ushr(tv, 8) & 255)
                blk_buf[pos_b + 2] = u8(ushr(tv, 16) & 255)
                blk_buf[pos_b + 3] = u8(ushr(tv, 24) & 255)
                if pos_w == 15:
                    for sb in range(0, 1):
                        for i in range(0, 16):
                            off: i64 = sb * 64 + i * 4
                            b0: i64 = i64(blk_buf[off]) << 24
                            b1: i64 = i64(blk_buf[off + 1]) << 16
                            b2: i64 = i64(blk_buf[off + 2]) << 8
                            b3: i64 = i64(blk_buf[off + 3])
                            w[i] = u32(b0 | b1 | b2 | b3)
                        for i in range(16, 64):
                            w15: i64 = w[i - 15] & 4294967295
                            s0: i64 = u32((ushr(w15, 7) | (w15 << 25)) ^ (ushr(w15, 18) | (w15 << 14)) ^ ushr(w15, 3))
                            w2: i64 = w[i - 2] & 4294967295
                            s1: i64 = u32((ushr(w2, 17) | (w2 << 15)) ^ (ushr(w2, 19) | (w2 << 13)) ^ ushr(w2, 10))
                            w[i] = u32((w[i - 16] & 4294967295) + s0 + (w[i - 7] & 4294967295) + s1)
                        a: i64 = st[0] & 4294967295
                        b: i64 = st[1] & 4294967295
                        c: i64 = st[2] & 4294967295
                        d: i64 = st[3] & 4294967295
                        e: i64 = st[4] & 4294967295
                        f: i64 = st[5] & 4294967295
                        g: i64 = st[6] & 4294967295
                        h: i64 = st[7] & 4294967295
                        for i in range(0, 64):
                            S1: i64 = u32((ushr(e, 6) | (e << 26)) ^ (ushr(e, 11) | (e << 21)) ^ (ushr(e, 25) | (e << 7)))
                            ch: i64 = u32((e & f) ^ ((e ^ 4294967295) & g))
                            t1: i64 = u32(h + S1 + ch + (k[i] & 4294967295) + (w[i] & 4294967295))
                            S0: i64 = u32((ushr(a, 2) | (a << 30)) ^ (ushr(a, 13) | (a << 19)) ^ (ushr(a, 22) | (a << 10)))
                            maj: i64 = u32((a & b) ^ (a & c) ^ (b & c))
                            t2: i64 = u32(S0 + maj)
                            h = g
                            g = f
                            f = e
                            e = u32(d + t1)
                            d = c
                            c = b
                            b = a
                            a = u32(t1 + t2)
                        st[0] = u32((st[0] & 4294967295) + a)
                        st[1] = u32((st[1] & 4294967295) + b)
                        st[2] = u32((st[2] & 4294967295) + c)
                        st[3] = u32((st[3] & 4294967295) + d)
                        st[4] = u32((st[4] & 4294967295) + e)
                        st[5] = u32((st[5] & 4294967295) + f)
                        st[6] = u32((st[6] & 4294967295) + g)
                        st[7] = u32((st[7] & 4294967295) + h)

            blk_buf[rem_pos] = u8(0x80)
            for j in range(rem_pos + 1, len_off):
                blk_buf[j] = u8(0)
            blk_buf[len_off] = u8(ushr(bit_len, 56) & 255)
            blk_buf[len_off + 1] = u8(ushr(bit_len, 48) & 255)
            blk_buf[len_off + 2] = u8(ushr(bit_len, 40) & 255)
            blk_buf[len_off + 3] = u8(ushr(bit_len, 32) & 255)
            blk_buf[len_off + 4] = u8(ushr(bit_len, 24) & 255)
            blk_buf[len_off + 5] = u8(ushr(bit_len, 16) & 255)
            blk_buf[len_off + 6] = u8(ushr(bit_len, 8) & 255)
            blk_buf[len_off + 7] = u8(bit_len & 255)

            for tb in range(0, tail_blocks):
                for i in range(0, 16):
                    off: i64 = tb * 64 + i * 4
                    b0: i64 = i64(blk_buf[off]) << 24
                    b1: i64 = i64(blk_buf[off + 1]) << 16
                    b2: i64 = i64(blk_buf[off + 2]) << 8
                    b3: i64 = i64(blk_buf[off + 3])
                    w[i] = u32(b0 | b1 | b2 | b3)
                for i in range(16, 64):
                    w15: i64 = w[i - 15] & 4294967295
                    s0: i64 = u32((ushr(w15, 7) | (w15 << 25)) ^ (ushr(w15, 18) | (w15 << 14)) ^ ushr(w15, 3))
                    w2: i64 = w[i - 2] & 4294967295
                    s1: i64 = u32((ushr(w2, 17) | (w2 << 15)) ^ (ushr(w2, 19) | (w2 << 13)) ^ ushr(w2, 10))
                    w[i] = u32((w[i - 16] & 4294967295) + s0 + (w[i - 7] & 4294967295) + s1)
                a: i64 = st[0] & 4294967295
                b: i64 = st[1] & 4294967295
                c: i64 = st[2] & 4294967295
                d: i64 = st[3] & 4294967295
                e: i64 = st[4] & 4294967295
                f: i64 = st[5] & 4294967295
                g: i64 = st[6] & 4294967295
                h: i64 = st[7] & 4294967295
                for i in range(0, 64):
                    S1: i64 = u32((ushr(e, 6) | (e << 26)) ^ (ushr(e, 11) | (e << 21)) ^ (ushr(e, 25) | (e << 7)))
                    ch: i64 = u32((e & f) ^ ((e ^ 4294967295) & g))
                    t1: i64 = u32(h + S1 + ch + (k[i] & 4294967295) + (w[i] & 4294967295))
                    S0: i64 = u32((ushr(a, 2) | (a << 30)) ^ (ushr(a, 13) | (a << 19)) ^ (ushr(a, 22) | (a << 10)))
                    maj: i64 = u32((a & b) ^ (a & c) ^ (b & c))
                    t2: i64 = u32(S0 + maj)
                    h = g
                    g = f
                    f = e
                    e = u32(d + t1)
                    d = c
                    c = b
                    b = a
                    a = u32(t1 + t2)
                st[0] = u32((st[0] & 4294967295) + a)
                st[1] = u32((st[1] & 4294967295) + b)
                st[2] = u32((st[2] & 4294967295) + c)
                st[3] = u32((st[3] & 4294967295) + d)
                st[4] = u32((st[4] & 4294967295) + e)
                st[5] = u32((st[5] & 4294967295) + f)
                st[6] = u32((st[6] & 4294967295) + g)
                st[7] = u32((st[7] & 4294967295) + h)

            out_off: i64 = blk_id * 32
            for i in range(0, 8):
                sv: i64 = st[i] & 4294967295
                o0: u8 = u8(ushr(sv, 24) & 255)
                o1: u8 = u8(ushr(sv, 16) & 255)
                o2: u8 = u8(ushr(sv, 8) & 255)
                o3: u8 = u8(sv & 255)
                prev[i * 4] = o0
                prev[i * 4 + 1] = o1
                prev[i * 4 + 2] = o2
                prev[i * 4 + 3] = o3
                out[out_off + i * 4] = o0
                out[out_off + i * 4 + 1] = o1
                out[out_off + i * 4 + 2] = o2
                out[out_off + i * 4 + 3] = o3
        return num_blocks * 32

    return stdlib_chained_block_hash_sha256_i32


def sha256(data: Any) -> bytes:
    """FIPS 180-4 SHA-256 digest (32 bytes, 100% bit-exact with `hashlib.sha256`, HW SHA-256 lowered)."""
    out = bytearray(32)
    if np is not None:
        buf = (
            np.frombuffer(data, dtype=np.uint8)
            if isinstance(data, (bytes, bytearray, memoryview))
            else np.ascontiguousarray(data, dtype=np.uint8).ravel()
        )
        get_sha256()(buf, memoryview(out))
        return bytes(out)
    mv = memoryview(data).cast("B")
    get_sha256()(mv, memoryview(out))
    return bytes(out)


def chained_block_hash_sha256_i32(
    tokens_i32: Any,
    block_size: int,
    seed_32: Optional[bytes] = None,
) -> Any:
    """Chained prefix-cache SHA-256 over `num_blocks` of `block_size` i32 tokens in one verified call.

    For each block `b`, computes `out[b*32:(b+1)*32] = SHA256(prev_hash[32B] || block_tokens_le)`.
    Returns `np.ndarray` (`uint8`, length `num_blocks * 32`) when NumPy is installed, else `bytearray`.
    """
    bs = int(block_size)
    if bs < 1 or bs > 65536:
        raise ValueError(f"block_size must be in [1, 65536], got {bs}")
    if seed_32 is None:
        seed_bytes = b"\x00" * 32
    else:
        seed_bytes = bytes(seed_32)
        if len(seed_bytes) != 32:
            raise ValueError(f"seed_32 must be exactly 32 bytes, got {len(seed_bytes)}")

    if np is not None:
        tok_buf = np.ascontiguousarray(tokens_i32, dtype=np.int32).ravel()
        n_toks = int(tok_buf.size)
        if n_toks == 0:
            return np.empty(0, dtype=np.uint8)
        if n_toks % bs != 0:
            raise ValueError(f"len(tokens_i32)={n_toks} must be a multiple of block_size={bs}")
        num_blocks = n_toks // bs
        seed_arr = np.frombuffer(seed_bytes, dtype=np.uint8)
        out_arr = np.empty(num_blocks * 32, dtype=np.uint8)
        get_chained_block_hash_sha256_i32()(tok_buf, bs, num_blocks, seed_arr, out_arr)
        return out_arr

    if isinstance(tokens_i32, array.array) and tokens_i32.typecode == "i":
        tok_mv = memoryview(tokens_i32)
    elif isinstance(tokens_i32, memoryview) and tokens_i32.format == "i":
        tok_mv = tokens_i32
    else:
        tok_mv = memoryview(array.array("i", tokens_i32))
    n_toks = len(tok_mv)
    if n_toks == 0:
        return bytearray(0)
    if n_toks % bs != 0:
        raise ValueError(f"len(tokens_i32)={n_toks} must be a multiple of block_size={bs}")
    num_blocks = n_toks // bs
    out_ba = bytearray(num_blocks * 32)
    get_chained_block_hash_sha256_i32()(tok_mv, bs, num_blocks, memoryview(seed_bytes), memoryview(out_ba))
    return out_ba


@lru_cache(maxsize=1)
def get_xxh3_128() -> Any:
    @verified
    def stdlib_xxh3_128(src: Slice[u8], out: MutSlice[u8]) -> i64:
        requires(len(src) >= 0)
        requires(len(src) <= 1000000000)
        requires(len(out) == 16)
        ensures(result >= 1)

        sec: LocalArray[u8, 192] = local_array(u8, 192)
        sec[0] = u8(0xB8)
        sec[1] = u8(0xFE)
        sec[2] = u8(0x6C)
        sec[3] = u8(0x39)
        sec[4] = u8(0x23)
        sec[5] = u8(0xA4)
        sec[6] = u8(0x4B)
        sec[7] = u8(0xBE)
        sec[8] = u8(0x7C)
        sec[9] = u8(0x01)
        sec[10] = u8(0x81)
        sec[11] = u8(0x2C)
        sec[12] = u8(0xF7)
        sec[13] = u8(0x21)
        sec[14] = u8(0xAD)
        sec[15] = u8(0x1C)
        sec[16] = u8(0xDE)
        sec[17] = u8(0xD4)
        sec[18] = u8(0x6D)
        sec[19] = u8(0xE9)
        sec[20] = u8(0x83)
        sec[21] = u8(0x90)
        sec[22] = u8(0x97)
        sec[23] = u8(0xDB)
        sec[24] = u8(0x72)
        sec[25] = u8(0x40)
        sec[26] = u8(0xA4)
        sec[27] = u8(0xA4)
        sec[28] = u8(0xB7)
        sec[29] = u8(0xB3)
        sec[30] = u8(0x67)
        sec[31] = u8(0x1F)
        sec[32] = u8(0xCB)
        sec[33] = u8(0x79)
        sec[34] = u8(0xE6)
        sec[35] = u8(0x4E)
        sec[36] = u8(0xCC)
        sec[37] = u8(0xC0)
        sec[38] = u8(0xE5)
        sec[39] = u8(0x78)
        sec[40] = u8(0x82)
        sec[41] = u8(0x5A)
        sec[42] = u8(0xD0)
        sec[43] = u8(0x7D)
        sec[44] = u8(0xCC)
        sec[45] = u8(0xFF)
        sec[46] = u8(0x72)
        sec[47] = u8(0x21)
        sec[48] = u8(0xB8)
        sec[49] = u8(0x08)
        sec[50] = u8(0x46)
        sec[51] = u8(0x74)
        sec[52] = u8(0xF7)
        sec[53] = u8(0x43)
        sec[54] = u8(0x24)
        sec[55] = u8(0x8E)
        sec[56] = u8(0xE0)
        sec[57] = u8(0x35)
        sec[58] = u8(0x90)
        sec[59] = u8(0xE6)
        sec[60] = u8(0x81)
        sec[61] = u8(0x3A)
        sec[62] = u8(0x26)
        sec[63] = u8(0x4C)
        sec[64] = u8(0x3C)
        sec[65] = u8(0x28)
        sec[66] = u8(0x52)
        sec[67] = u8(0xBB)
        sec[68] = u8(0x91)
        sec[69] = u8(0xC3)
        sec[70] = u8(0x00)
        sec[71] = u8(0xCB)
        sec[72] = u8(0x88)
        sec[73] = u8(0xD0)
        sec[74] = u8(0x65)
        sec[75] = u8(0x8B)
        sec[76] = u8(0x1B)
        sec[77] = u8(0x53)
        sec[78] = u8(0x2E)
        sec[79] = u8(0xA3)
        sec[80] = u8(0x71)
        sec[81] = u8(0x64)
        sec[82] = u8(0x48)
        sec[83] = u8(0x97)
        sec[84] = u8(0xA2)
        sec[85] = u8(0x0D)
        sec[86] = u8(0xF9)
        sec[87] = u8(0x4E)
        sec[88] = u8(0x38)
        sec[89] = u8(0x19)
        sec[90] = u8(0xEF)
        sec[91] = u8(0x46)
        sec[92] = u8(0xA9)
        sec[93] = u8(0xDE)
        sec[94] = u8(0xAC)
        sec[95] = u8(0xD8)
        sec[96] = u8(0xA8)
        sec[97] = u8(0xFA)
        sec[98] = u8(0x76)
        sec[99] = u8(0x3F)
        sec[100] = u8(0xE3)
        sec[101] = u8(0x9C)
        sec[102] = u8(0x34)
        sec[103] = u8(0x3F)
        sec[104] = u8(0xF9)
        sec[105] = u8(0xDC)
        sec[106] = u8(0xBB)
        sec[107] = u8(0xC7)
        sec[108] = u8(0xC7)
        sec[109] = u8(0x0B)
        sec[110] = u8(0x4F)
        sec[111] = u8(0x1D)
        sec[112] = u8(0x8A)
        sec[113] = u8(0x51)
        sec[114] = u8(0xE0)
        sec[115] = u8(0x4B)
        sec[116] = u8(0xCD)
        sec[117] = u8(0xB4)
        sec[118] = u8(0x59)
        sec[119] = u8(0x31)
        sec[120] = u8(0xC8)
        sec[121] = u8(0x9F)
        sec[122] = u8(0x7E)
        sec[123] = u8(0xC9)
        sec[124] = u8(0xD9)
        sec[125] = u8(0x78)
        sec[126] = u8(0x73)
        sec[127] = u8(0x64)
        sec[128] = u8(0xEA)
        sec[129] = u8(0xC5)
        sec[130] = u8(0xAC)
        sec[131] = u8(0x83)
        sec[132] = u8(0x34)
        sec[133] = u8(0xD3)
        sec[134] = u8(0xEB)
        sec[135] = u8(0xC3)
        sec[136] = u8(0xC5)
        sec[137] = u8(0x81)
        sec[138] = u8(0xA0)
        sec[139] = u8(0xFF)
        sec[140] = u8(0xFA)
        sec[141] = u8(0x13)
        sec[142] = u8(0x63)
        sec[143] = u8(0xEB)
        sec[144] = u8(0x17)
        sec[145] = u8(0x0D)
        sec[146] = u8(0xDD)
        sec[147] = u8(0x51)
        sec[148] = u8(0xB7)
        sec[149] = u8(0xF0)
        sec[150] = u8(0xDA)
        sec[151] = u8(0x49)
        sec[152] = u8(0xD3)
        sec[153] = u8(0x16)
        sec[154] = u8(0x55)
        sec[155] = u8(0x26)
        sec[156] = u8(0x29)
        sec[157] = u8(0xD4)
        sec[158] = u8(0x68)
        sec[159] = u8(0x9E)
        sec[160] = u8(0x2B)
        sec[161] = u8(0x16)
        sec[162] = u8(0xBE)
        sec[163] = u8(0x58)
        sec[164] = u8(0x7D)
        sec[165] = u8(0x47)
        sec[166] = u8(0xA1)
        sec[167] = u8(0xFC)
        sec[168] = u8(0x8F)
        sec[169] = u8(0xF8)
        sec[170] = u8(0xB8)
        sec[171] = u8(0xD1)
        sec[172] = u8(0x7A)
        sec[173] = u8(0xD0)
        sec[174] = u8(0x31)
        sec[175] = u8(0xCE)
        sec[176] = u8(0x45)
        sec[177] = u8(0xCB)
        sec[178] = u8(0x3A)
        sec[179] = u8(0x8F)
        sec[180] = u8(0x95)
        sec[181] = u8(0x16)
        sec[182] = u8(0x04)
        sec[183] = u8(0x28)
        sec[184] = u8(0xAF)
        sec[185] = u8(0xD7)
        sec[186] = u8(0xFB)
        sec[187] = u8(0xCA)
        sec[188] = u8(0xBB)
        sec[189] = u8(0x4B)
        sec[190] = u8(0x40)
        sec[191] = u8(0x7E)

        n: i64 = len(src)
        h_lo0: i64 = 0
        h_lo1: i64 = 0
        h_hi0: i64 = 0
        h_hi1: i64 = 0

        if n == 0:
            # Official XXH3-128 empty digest: high64=0x99aa06d3014798d8, low64=0x6001c324468d497f
            h_hi1 = 0x99AA06D3
            h_hi0 = 0x014798D8
            h_lo1 = 0x6001C324
            h_lo0 = 0x468D497F
        elif n >= 1 and n <= 3:
            c1: i64 = i64(src[0])
            c2: i64 = c1
            if n >= 2:
                c2 = i64(src[1])
            c3: i64 = i64(src[n - 1])
            combl: i64 = u32((c1 << 16) | (c2 << 24) | c3 | (n << 8))
            sw: i64 = u32(((combl & 255) << 24) | (((combl >> 8) & 255) << 16) | (((combl >> 16) & 255) << 8) | ushr(combl, 24))
            combh: i64 = u32((sw << 13) | ushr(sw, 19))
            s0: i64 = u32(i64(sec[0]) | (i64(sec[1]) << 8) | (i64(sec[2]) << 16) | (i64(sec[3]) << 24))
            s1: i64 = u32(i64(sec[4]) | (i64(sec[5]) << 8) | (i64(sec[6]) << 16) | (i64(sec[7]) << 24))
            s2: i64 = u32(i64(sec[8]) | (i64(sec[9]) << 8) | (i64(sec[10]) << 16) | (i64(sec[11]) << 24))
            s3: i64 = u32(i64(sec[12]) | (i64(sec[13]) << 8) | (i64(sec[14]) << 16) | (i64(sec[15]) << 24))
            # XXH64_avalanche on both halves (keyed_lo and keyed_hi have upper 32 bits = 0)
            for which in range(0, 2):
                v0: i64 = u32(combl ^ (s0 ^ s1))
                v1: i64 = 0
                if which == 1:
                    v0 = u32(combh ^ (s2 ^ s3))
                # v ^= v >> 33 (v1 is 0 -> no-op, kept general)
                v0 = u32(v0 ^ ushr(v1, 1))
                # v *= PRIME64_2 (lo=0x27D4EB4F, hi=0xC2B2AE3D)
                q00: u64 = u64(v0) * u64(0x27D4EB4F)
                q01: u64 = u64(v0) * u64(0xC2B2AE3D)
                q10: u64 = u64(v1) * u64(0x27D4EB4F)
                v0 = u32(q00)
                v1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
                # v ^= v >> 29
                v0 = u32(v0 ^ (ushr(v0, 29) | (v1 << 3)))
                v1 = u32(v1 ^ ushr(v1, 29))
                # v *= PRIME64_3 (lo=0x9E3779F9, hi=0x165667B1)
                q00 = u64(v0) * u64(0x9E3779F9)
                q01 = u64(v0) * u64(0x165667B1)
                q10 = u64(v1) * u64(0x9E3779F9)
                v0 = u32(q00)
                v1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
                # v ^= v >> 32
                v0 = v0 ^ v1
                if which == 0:
                    h_lo0 = v0
                    h_lo1 = v1
                else:
                    h_hi0 = v0
                    h_hi1 = v1
        elif n >= 4 and n <= 8:
            in_lo: i64 = u32(i64(src[0]) | (i64(src[1]) << 8) | (i64(src[2]) << 16) | (i64(src[3]) << 24))
            in_hi: i64 = u32(i64(src[n - 4]) | (i64(src[n - 3]) << 8) | (i64(src[n - 2]) << 16) | (i64(src[n - 1]) << 24))
            bf0: i64 = u32(i64(sec[16]) | (i64(sec[17]) << 8) | (i64(sec[18]) << 16) | (i64(sec[19]) << 24)) ^ u32(i64(sec[24]) | (i64(sec[25]) << 8) | (i64(sec[26]) << 16) | (i64(sec[27]) << 24))
            bf1: i64 = u32(i64(sec[20]) | (i64(sec[21]) << 8) | (i64(sec[22]) << 16) | (i64(sec[23]) << 24)) ^ u32(i64(sec[28]) | (i64(sec[29]) << 8) | (i64(sec[30]) << 16) | (i64(sec[31]) << 24))
            k0: i64 = in_lo ^ bf0
            k1: i64 = in_hi ^ bf1
            # mult64to128(keyed, PRIME64_1 + (n << 2))
            p1s: i64 = 0x85EBCA87 + (n << 2)
            pr0: i64 = u32(p1s)
            pr1: i64 = u32(0x9E3779B1 + ushr(p1s, 32))
            m00: u64 = u64(k0) * u64(pr0)
            m01: u64 = u64(k0) * u64(pr1)
            m10: u64 = u64(k1) * u64(pr0)
            m11: u64 = u64(k1) * u64(pr1)
            mid1: i64 = u32(m00 >> u64(32)) + u32(m01) + u32(m10)
            ml0: i64 = u32(m00)
            ml1: i64 = u32(mid1)
            mid2: i64 = u32(m01 >> u64(32)) + u32(m10 >> u64(32)) + ushr(mid1, 32) + u32(m11)
            mh0: i64 = u32(mid2)
            mh1: i64 = u32(u32(m11 >> u64(32)) + ushr(mid2, 32))
            # mh += ml << 1
            sh0: i64 = u32(ml0 << 1)
            sh1: i64 = u32((ml1 << 1) | ushr(ml0, 31))
            sa0: i64 = mh0 + sh0
            mh0 = u32(sa0)
            mh1 = u32(mh1 + sh1 + ushr(sa0, 32))
            # ml ^= mh >> 3
            ml0 = u32(ml0 ^ (ushr(mh0, 3) | (mh1 << 29)))
            ml1 = u32(ml1 ^ ushr(mh1, 3))
            # ml = xorshift64(ml, 35)
            ml0 = u32(ml0 ^ ushr(ml1, 3))
            # ml *= PRIME_MX2 (lo=0x1E98DF25, hi=0x9FB21C65)
            q00: u64 = u64(ml0) * u64(0x1E98DF25)
            q01: u64 = u64(ml0) * u64(0x9FB21C65)
            q10: u64 = u64(ml1) * u64(0x1E98DF25)
            ml0 = u32(q00)
            ml1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
            # ml = xorshift64(ml, 28)
            ml0 = u32(ml0 ^ (ushr(ml0, 28) | (ml1 << 4)))
            ml1 = u32(ml1 ^ ushr(ml1, 28))
            # mh = XXH3_avalanche(mh): xorshift 37, * PRIME_MX1 (lo=0x9E3779F9, hi=0x16566791), xorshift 32
            mh0 = u32(mh0 ^ ushr(mh1, 5))
            q00 = u64(mh0) * u64(0x9E3779F9)
            q01 = u64(mh0) * u64(0x16566791)
            q10 = u64(mh1) * u64(0x9E3779F9)
            mh0 = u32(q00)
            mh1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
            mh0 = mh0 ^ mh1
            h_lo0 = ml0
            h_lo1 = ml1
            h_hi0 = mh0
            h_hi1 = mh1
        elif n >= 9 and n <= 16:
            il0: i64 = u32(i64(src[0]) | (i64(src[1]) << 8) | (i64(src[2]) << 16) | (i64(src[3]) << 24))
            il1: i64 = u32(i64(src[4]) | (i64(src[5]) << 8) | (i64(src[6]) << 16) | (i64(src[7]) << 24))
            ih0: i64 = u32(i64(src[n - 8]) | (i64(src[n - 7]) << 8) | (i64(src[n - 6]) << 16) | (i64(src[n - 5]) << 24))
            ih1: i64 = u32(i64(src[n - 4]) | (i64(src[n - 3]) << 8) | (i64(src[n - 2]) << 16) | (i64(src[n - 1]) << 24))
            bfl0: i64 = u32(i64(sec[32]) | (i64(sec[33]) << 8) | (i64(sec[34]) << 16) | (i64(sec[35]) << 24)) ^ u32(i64(sec[40]) | (i64(sec[41]) << 8) | (i64(sec[42]) << 16) | (i64(sec[43]) << 24))
            bfl1: i64 = u32(i64(sec[36]) | (i64(sec[37]) << 8) | (i64(sec[38]) << 16) | (i64(sec[39]) << 24)) ^ u32(i64(sec[44]) | (i64(sec[45]) << 8) | (i64(sec[46]) << 16) | (i64(sec[47]) << 24))
            bfh0: i64 = u32(i64(sec[48]) | (i64(sec[49]) << 8) | (i64(sec[50]) << 16) | (i64(sec[51]) << 24)) ^ u32(i64(sec[56]) | (i64(sec[57]) << 8) | (i64(sec[58]) << 16) | (i64(sec[59]) << 24))
            bfh1: i64 = u32(i64(sec[52]) | (i64(sec[53]) << 8) | (i64(sec[54]) << 16) | (i64(sec[55]) << 24)) ^ u32(i64(sec[60]) | (i64(sec[61]) << 8) | (i64(sec[62]) << 16) | (i64(sec[63]) << 24))
            xl0: i64 = il0 ^ ih0 ^ bfl0
            xl1: i64 = il1 ^ ih1 ^ bfl1
            # m128 = mult64to128(xl, PRIME64_1)
            m00: u64 = u64(xl0) * u64(0x85EBCA87)
            m01: u64 = u64(xl0) * u64(0x9E3779B1)
            m10: u64 = u64(xl1) * u64(0x85EBCA87)
            m11: u64 = u64(xl1) * u64(0x9E3779B1)
            mid1: i64 = u32(m00 >> u64(32)) + u32(m01) + u32(m10)
            ml0: i64 = u32(m00)
            ml1: i64 = u32(mid1)
            mid2: i64 = u32(m01 >> u64(32)) + u32(m10 >> u64(32)) + ushr(mid1, 32) + u32(m11)
            mh0: i64 = u32(mid2)
            mh1: i64 = u32(u32(m11 >> u64(32)) + ushr(mid2, 32))
            # ml += (n - 1) << 54 (adds ((n - 1) << 22) to ml1)
            ml1 = u32(ml1 + ((n - 1) << 22))
            # ih ^= bfh
            ih0 = ih0 ^ bfh0
            ih1 = ih1 ^ bfh1
            # mh += ih + (ih0 * (PRIME32_2 - 1))
            pr_ih: u64 = u64(ih0) * u64(0x85EBCA76)
            sa0: i64 = mh0 + ih0 + u32(pr_ih)
            mh0 = u32(sa0)
            mh1 = u32(mh1 + ih1 + u32(pr_ih >> u64(32)) + ushr(sa0, 32))
            # ml ^= swap64(mh)
            sw_lo: i64 = u32(((mh1 & 255) << 24) | (((mh1 >> 8) & 255) << 16) | (((mh1 >> 16) & 255) << 8) | ushr(mh1, 24))
            sw_hi: i64 = u32(((mh0 & 255) << 24) | (((mh0 >> 8) & 255) << 16) | (((mh0 >> 16) & 255) << 8) | ushr(mh0, 24))
            ml0 = ml0 ^ sw_lo
            ml1 = ml1 ^ sw_hi
            # h128 = mult64to128(ml, PRIME64_2); h128.hi += mh * PRIME64_2
            m00 = u64(ml0) * u64(0x27D4EB4F)
            m01 = u64(ml0) * u64(0xC2B2AE3D)
            m10 = u64(ml1) * u64(0x27D4EB4F)
            m11 = u64(ml1) * u64(0xC2B2AE3D)
            mid1 = u32(m00 >> u64(32)) + u32(m01) + u32(m10)
            rl0: i64 = u32(m00)
            rl1: i64 = u32(mid1)
            mid2 = u32(m01 >> u64(32)) + u32(m10 >> u64(32)) + ushr(mid1, 32) + u32(m11)
            rh0: i64 = u32(mid2)
            rh1: i64 = u32(u32(m11 >> u64(32)) + ushr(mid2, 32))
            q00: u64 = u64(mh0) * u64(0x27D4EB4F)
            q01: u64 = u64(mh0) * u64(0xC2B2AE3D)
            q10: u64 = u64(mh1) * u64(0x27D4EB4F)
            sa1: i64 = rh0 + u32(q00)
            rh0 = u32(sa1)
            rh1 = u32(rh1 + u32(q00 >> u64(32)) + u32(q01) + u32(q10) + ushr(sa1, 32))
            # XXH3_avalanche(rl) and XXH3_avalanche(rh)
            rl0 = u32(rl0 ^ ushr(rl1, 5))
            q00 = u64(rl0) * u64(0x9E3779F9)
            q01 = u64(rl0) * u64(0x16566791)
            q10 = u64(rl1) * u64(0x9E3779F9)
            rl0 = u32(q00)
            rl1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
            rl0 = rl0 ^ rl1
            rh0 = u32(rh0 ^ ushr(rh1, 5))
            q00 = u64(rh0) * u64(0x9E3779F9)
            q01 = u64(rh0) * u64(0x16566791)
            q10 = u64(rh1) * u64(0x9E3779F9)
            rh0 = u32(q00)
            rh1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
            rh0 = rh0 ^ rh1
            h_lo0 = rl0
            h_lo1 = rl1
            h_hi0 = rh0
            h_hi1 = rh1
        elif n >= 17 and n <= 240:
            # Unified 17..128 and 129..240 regimes
            np0: u64 = u64(n) * u64(0x85EBCA87)
            np1: u64 = u64(n) * u64(0x9E3779B1)
            al0: i64 = u32(np0)
            al1: i64 = u32(u32(np0 >> u64(32)) + u32(np1))
            ah0: i64 = 0
            ah1: i64 = 0
            is_mid: i64 = 0
            n_iters: i64 = 1 + (n - 1) // 32
            nb_rounds: i64 = n // 32
            if n > 128:
                is_mid = 1
                n_iters = nb_rounds + 1
            for r in range(0, n_iters):
                al0 = u32(al0)
                al1 = u32(al1)
                ah0 = u32(ah0)
                ah1 = u32(ah1)
                if is_mid == 1 and r == 4:
                    al0 = u32(al0 ^ ushr(al1, 5))
                    q00: u64 = u64(al0) * u64(0x9E3779F9)
                    q01: u64 = u64(al0) * u64(0x16566791)
                    q10: u64 = u64(al1) * u64(0x9E3779F9)
                    al0 = u32(q00)
                    al1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
                    al0 = al0 ^ al1
                    ah0 = u32(ah0 ^ ushr(ah1, 5))
                    q00 = u64(ah0) * u64(0x9E3779F9)
                    q01 = u64(ah0) * u64(0x16566791)
                    q10 = u64(ah1) * u64(0x9E3779F9)
                    ah0 = u32(q00)
                    ah1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
                    ah0 = ah0 ^ ah1
                o1: i64 = 0
                o2: i64 = 0
                so: i64 = 0
                if is_mid == 0:
                    p: i64 = n_iters - 1 - r
                    o1 = p * 16
                    o2 = n - (p + 1) * 16
                    so = p * 32
                elif r < 4:
                    o1 = r * 32
                    o2 = r * 32 + 16
                    so = r * 32
                elif r < nb_rounds:
                    o1 = r * 32
                    o2 = r * 32 + 16
                    so = 3 + (r - 4) * 32
                else:
                    o1 = n - 16
                    o2 = n - 32
                    so = 103
                if o1 >= 0 and o1 + 16 <= n and o2 >= 0 and o2 + 16 <= n and so >= 0 and so + 32 <= 192:
                    d1a0: i64 = u32(i64(src[o1]) | (i64(src[o1 + 1]) << 8) | (i64(src[o1 + 2]) << 16) | (i64(src[o1 + 3]) << 24))
                    d1a1: i64 = u32(i64(src[o1 + 4]) | (i64(src[o1 + 5]) << 8) | (i64(src[o1 + 6]) << 16) | (i64(src[o1 + 7]) << 24))
                    d1b0: i64 = u32(i64(src[o1 + 8]) | (i64(src[o1 + 9]) << 8) | (i64(src[o1 + 10]) << 16) | (i64(src[o1 + 11]) << 24))
                    d1b1: i64 = u32(i64(src[o1 + 12]) | (i64(src[o1 + 13]) << 8) | (i64(src[o1 + 14]) << 16) | (i64(src[o1 + 15]) << 24))
                    d2a0: i64 = u32(i64(src[o2]) | (i64(src[o2 + 1]) << 8) | (i64(src[o2 + 2]) << 16) | (i64(src[o2 + 3]) << 24))
                    d2a1: i64 = u32(i64(src[o2 + 4]) | (i64(src[o2 + 5]) << 8) | (i64(src[o2 + 6]) << 16) | (i64(src[o2 + 7]) << 24))
                    d2b0: i64 = u32(i64(src[o2 + 8]) | (i64(src[o2 + 9]) << 8) | (i64(src[o2 + 10]) << 16) | (i64(src[o2 + 11]) << 24))
                    d2b1: i64 = u32(i64(src[o2 + 12]) | (i64(src[o2 + 13]) << 8) | (i64(src[o2 + 14]) << 16) | (i64(src[o2 + 15]) << 24))
                    # mix16b(d1, sec[so..so+16])
                    sa0: i64 = d1a0 ^ u32(i64(sec[so]) | (i64(sec[so + 1]) << 8) | (i64(sec[so + 2]) << 16) | (i64(sec[so + 3]) << 24))
                    sa1: i64 = d1a1 ^ u32(i64(sec[so + 4]) | (i64(sec[so + 5]) << 8) | (i64(sec[so + 6]) << 16) | (i64(sec[so + 7]) << 24))
                    sb0: i64 = d1b0 ^ u32(i64(sec[so + 8]) | (i64(sec[so + 9]) << 8) | (i64(sec[so + 10]) << 16) | (i64(sec[so + 11]) << 24))
                    sb1: i64 = d1b1 ^ u32(i64(sec[so + 12]) | (i64(sec[so + 13]) << 8) | (i64(sec[so + 14]) << 16) | (i64(sec[so + 15]) << 24))
                    m00: u64 = u64(sa0) * u64(sb0)
                    m01: u64 = u64(sa0) * u64(sb1)
                    m10: u64 = u64(sa1) * u64(sb0)
                    m11: u64 = u64(sa1) * u64(sb1)
                    mid1: i64 = u32(m00 >> u64(32)) + u32(m01) + u32(m10)
                    mid2: i64 = u32(m01 >> u64(32)) + u32(m10 >> u64(32)) + ushr(mid1, 32) + u32(m11)
                    f1_0: i64 = u32(m00) ^ u32(mid2)
                    f1_1: i64 = u32(mid1) ^ u32(u32(m11 >> u64(32)) + ushr(mid2, 32))
                    # al += f1; al ^= (d2a + d2b)
                    s_al: i64 = al0 + f1_0
                    al0 = u32(s_al)
                    al1 = u32(al1 + f1_1 + ushr(s_al, 32))
                    s_d2: i64 = d2a0 + d2b0
                    al0 = al0 ^ u32(s_d2)
                    al1 = al1 ^ u32(d2a1 + d2b1 + ushr(s_d2, 32))
                    # mix16b(d2, sec[so+16..so+32])
                    sc0: i64 = d2a0 ^ u32(i64(sec[so + 16]) | (i64(sec[so + 17]) << 8) | (i64(sec[so + 18]) << 16) | (i64(sec[so + 19]) << 24))
                    sc1: i64 = d2a1 ^ u32(i64(sec[so + 20]) | (i64(sec[so + 21]) << 8) | (i64(sec[so + 22]) << 16) | (i64(sec[so + 23]) << 24))
                    sd0: i64 = d2b0 ^ u32(i64(sec[so + 24]) | (i64(sec[so + 25]) << 8) | (i64(sec[so + 26]) << 16) | (i64(sec[so + 27]) << 24))
                    sd1: i64 = d2b1 ^ u32(i64(sec[so + 28]) | (i64(sec[so + 29]) << 8) | (i64(sec[so + 30]) << 16) | (i64(sec[so + 31]) << 24))
                    m00 = u64(sc0) * u64(sd0)
                    m01 = u64(sc0) * u64(sd1)
                    m10 = u64(sc1) * u64(sd0)
                    m11 = u64(sc1) * u64(sd1)
                    mid1 = u32(m00 >> u64(32)) + u32(m01) + u32(m10)
                    mid2 = u32(m01 >> u64(32)) + u32(m10 >> u64(32)) + ushr(mid1, 32) + u32(m11)
                    f2_0: i64 = u32(m00) ^ u32(mid2)
                    f2_1: i64 = u32(mid1) ^ u32(u32(m11 >> u64(32)) + ushr(mid2, 32))
                    # ah += f2; ah ^= (d1a + d1b)
                    s_ah: i64 = ah0 + f2_0
                    ah0 = u32(s_ah)
                    ah1 = u32(ah1 + f2_1 + ushr(s_ah, 32))
                    s_d1: i64 = d1a0 + d1b0
                    ah0 = ah0 ^ u32(s_d1)
                    ah1 = ah1 ^ u32(d1a1 + d1b1 + ushr(s_d1, 32))
            # lo = avalanche(al + ah)
            al0 = u32(al0)
            al1 = u32(al1)
            ah0 = u32(ah0)
            ah1 = u32(ah1)
            s_lo: i64 = al0 + ah0
            rl0: i64 = u32(s_lo)
            rl1: i64 = u32(al1 + ah1 + ushr(s_lo, 32))
            rl0 = u32(rl0 ^ ushr(rl1, 5))
            q00 = u64(rl0) * u64(0x9E3779F9)
            q01 = u64(rl0) * u64(0x16566791)
            q10 = u64(rl1) * u64(0x9E3779F9)
            rl0 = u32(q00)
            rl1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
            rl0 = rl0 ^ rl1
            # hi = -avalanche(al * PRIME64_1 + ah * PRIME64_4 + n * PRIME64_2)
            p1_00: u64 = u64(al0) * u64(0x85EBCA87)
            p1_01: u64 = u64(al0) * u64(0x9E3779B1)
            p1_10: u64 = u64(al1) * u64(0x85EBCA87)
            t1_0: i64 = u32(p1_00)
            t1_1: i64 = u32(u32(p1_00 >> u64(32)) + u32(p1_01) + u32(p1_10))
            p4_00: u64 = u64(ah0) * u64(0xC2B2AE63)
            p4_01: u64 = u64(ah0) * u64(0x85EBCA77)
            p4_10: u64 = u64(ah1) * u64(0xC2B2AE63)
            t4_0: i64 = u32(p4_00)
            t4_1: i64 = u32(u32(p4_00 >> u64(32)) + u32(p4_01) + u32(p4_10))
            p2_00: u64 = u64(n) * u64(0x27D4EB4F)
            p2_01: u64 = u64(n) * u64(0xC2B2AE3D)
            t2_0: i64 = u32(p2_00)
            t2_1: i64 = u32(u32(p2_00 >> u64(32)) + u32(p2_01))
            s_hi: i64 = t1_0 + t4_0 + t2_0
            rh0: i64 = u32(s_hi)
            rh1: i64 = u32(t1_1 + t4_1 + t2_1 + ushr(s_hi, 32))
            rh0 = u32(rh0 ^ ushr(rh1, 5))
            q00 = u64(rh0) * u64(0x9E3779F9)
            q01 = u64(rh0) * u64(0x16566791)
            q10 = u64(rh1) * u64(0x9E3779F9)
            rh0 = u32(q00)
            rh1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
            rh0 = rh0 ^ rh1
            # 2's complement negation mod 2^64: (~rh) + 1
            neg_s: i64 = (rh0 ^ 4294967295) + 1
            h_hi0 = u32(neg_s)
            h_hi1 = u32((rh1 ^ 4294967295) + ushr(neg_s, 32))
            h_lo0 = rl0
            h_lo1 = rl1
        elif n >= 241:
            acc_lo: LocalArray[i64, 8] = local_array(i64, 8)
            acc_hi: LocalArray[i64, 8] = local_array(i64, 8)
            acc_lo[0] = 0xC2B2AE3D
            acc_hi[0] = 0
            acc_lo[1] = 0x85EBCA87
            acc_hi[1] = 0x9E3779B1
            acc_lo[2] = 0x27D4EB4F
            acc_hi[2] = 0xC2B2AE3D
            acc_lo[3] = 0x9E3779F9
            acc_hi[3] = 0x165667B1
            acc_lo[4] = 0xC2B2AE63
            acc_hi[4] = 0x85EBCA77
            acc_lo[5] = 0x85EBCA77
            acc_hi[5] = 0
            acc_lo[6] = 0x165667C5
            acc_hi[6] = 0x27D4EB2F
            acc_lo[7] = 0x9E3779B1
            acc_hi[7] = 0

            nb_blocks: i64 = (n - 1) // 1024
            for blk in range(0, nb_blocks):
                blk_base: i64 = blk * 1024
                if blk_base >= 0 and blk_base + 1024 <= n:
                    for s in range(0, 16):
                        s_base: i64 = blk_base + s * 64
                        for i in range(0, 8):
                            boff: i64 = s_base + i * 8
                            soff: i64 = s * 8 + i * 8
                            if boff >= 0 and boff + 8 <= n and soff >= 0 and soff + 8 <= 192:
                                dv_lo: i64 = u32(i64(src[boff]) | (i64(src[boff + 1]) << 8) | (i64(src[boff + 2]) << 16) | (i64(src[boff + 3]) << 24))
                                dv_hi: i64 = u32(i64(src[boff + 4]) | (i64(src[boff + 5]) << 8) | (i64(src[boff + 6]) << 16) | (i64(src[boff + 7]) << 24))
                                sv_lo: i64 = u32(i64(sec[soff]) | (i64(sec[soff + 1]) << 8) | (i64(sec[soff + 2]) << 16) | (i64(sec[soff + 3]) << 24))
                                sv_hi: i64 = u32(i64(sec[soff + 4]) | (i64(sec[soff + 5]) << 8) | (i64(sec[soff + 6]) << 16) | (i64(sec[soff + 7]) << 24))
                                dk_lo: i64 = dv_lo ^ sv_lo
                                dk_hi: i64 = dv_hi ^ sv_hi
                                prod: u64 = u64(dk_lo) * u64(dk_hi)
                                pr_lo: i64 = u32(prod)
                                pr_hi: i64 = u32(prod >> u64(32))
                                p_idx: i64 = i ^ 1
                                s1: i64 = (acc_lo[p_idx] & 4294967295) + dv_lo
                                acc_lo[p_idx] = u32(s1)
                                acc_hi[p_idx] = u32((acc_hi[p_idx] & 4294967295) + dv_hi + ushr(s1, 32))
                                s0: i64 = (acc_lo[i] & 4294967295) + pr_lo
                                acc_lo[i] = u32(s0)
                                acc_hi[i] = u32((acc_hi[i] & 4294967295) + pr_hi + ushr(s0, 32))
                    for i in range(0, 8):
                        alo: i64 = acc_lo[i] & 4294967295
                        ahi: i64 = acc_hi[i] & 4294967295
                        xlo: i64 = u32(alo ^ ushr(ahi, 15))
                        xhi: i64 = ahi
                        koff: i64 = 128 + i * 8
                        klo: i64 = u32(i64(sec[koff]) | (i64(sec[koff + 1]) << 8) | (i64(sec[koff + 2]) << 16) | (i64(sec[koff + 3]) << 24))
                        khi: i64 = u32(i64(sec[koff + 4]) | (i64(sec[koff + 5]) << 8) | (i64(sec[koff + 6]) << 16) | (i64(sec[koff + 7]) << 24))
                        xlo = u32(xlo ^ klo)
                        xhi = u32(xhi ^ khi)
                        mp0: u64 = u64(xlo) * u64(2654435761)
                        mp1: u64 = u64(xhi) * u64(2654435761)
                        acc_lo[i] = u32(mp0)
                        acc_hi[i] = u32(u32(mp0 >> u64(32)) + u32(mp1))

            rem_bytes: i64 = (n - 1) - nb_blocks * 1024
            nb_stripes: i64 = 0
            if rem_bytes >= 0 and rem_bytes < 1024:
                nb_stripes = rem_bytes // 64
            for s in range(0, nb_stripes + 1):
                base_d: i64 = nb_blocks * 1024 + s * 64
                base_s: i64 = s * 8
                if s == nb_stripes:
                    base_d = n - 64
                    base_s = 121
                if base_d >= 0 and base_d + 64 <= n and base_s >= 0 and base_s + 64 <= 192:
                    for i in range(0, 8):
                        boff: i64 = base_d + i * 8
                        soff: i64 = base_s + i * 8
                        if boff >= 0 and boff + 8 <= n and soff >= 0 and soff + 8 <= 192:
                            dv_lo: i64 = u32(i64(src[boff]) | (i64(src[boff + 1]) << 8) | (i64(src[boff + 2]) << 16) | (i64(src[boff + 3]) << 24))
                            dv_hi: i64 = u32(i64(src[boff + 4]) | (i64(src[boff + 5]) << 8) | (i64(src[boff + 6]) << 16) | (i64(src[boff + 7]) << 24))
                            sv_lo: i64 = u32(i64(sec[soff]) | (i64(sec[soff + 1]) << 8) | (i64(sec[soff + 2]) << 16) | (i64(sec[soff + 3]) << 24))
                            sv_hi: i64 = u32(i64(sec[soff + 4]) | (i64(sec[soff + 5]) << 8) | (i64(sec[soff + 6]) << 16) | (i64(sec[soff + 7]) << 24))
                            dk_lo: i64 = dv_lo ^ sv_lo
                            dk_hi: i64 = dv_hi ^ sv_hi
                            prod: u64 = u64(dk_lo) * u64(dk_hi)
                            pr_lo: i64 = u32(prod)
                            pr_hi: i64 = u32(prod >> u64(32))
                            p_idx: i64 = i ^ 1
                            s1: i64 = (acc_lo[p_idx] & 4294967295) + dv_lo
                            acc_lo[p_idx] = u32(s1)
                            acc_hi[p_idx] = u32((acc_hi[p_idx] & 4294967295) + dv_hi + ushr(s1, 32))
                            s0: i64 = (acc_lo[i] & 4294967295) + pr_lo
                            acc_lo[i] = u32(s0)
                            acc_hi[i] = u32((acc_hi[i] & 4294967295) + pr_hi + ushr(s0, 32))

            # Merge accumulators into low64 (which=0) and high64 (which=1)
            for which in range(0, 2):
                ms_off: i64 = 11
                r0: i64 = 0
                r1: i64 = 0
                if which == 0:
                    np0: u64 = u64(n) * u64(0x85EBCA87)
                    np1: u64 = u64(n) * u64(0x9E3779B1)
                    r0 = u32(np0)
                    r1 = u32(u32(np0 >> u64(32)) + u32(np1))
                else:
                    ms_off = 117
                    np0 = u64(n) * u64(0x27D4EB4F)
                    np1 = u64(n) * u64(0xC2B2AE3D)
                    r0 = u32(np0) ^ 4294967295
                    r1 = u32(u32(np0 >> u64(32)) + u32(np1)) ^ 4294967295
                for i in range(0, 4):
                    r0 = u32(r0)
                    r1 = u32(r1)
                    so: i64 = ms_off + i * 16
                    a0: i64 = (acc_lo[i * 2] & 4294967295) ^ u32(i64(sec[so]) | (i64(sec[so + 1]) << 8) | (i64(sec[so + 2]) << 16) | (i64(sec[so + 3]) << 24))
                    a1: i64 = (acc_hi[i * 2] & 4294967295) ^ u32(i64(sec[so + 4]) | (i64(sec[so + 5]) << 8) | (i64(sec[so + 6]) << 16) | (i64(sec[so + 7]) << 24))
                    b0: i64 = (acc_lo[i * 2 + 1] & 4294967295) ^ u32(i64(sec[so + 8]) | (i64(sec[so + 9]) << 8) | (i64(sec[so + 10]) << 16) | (i64(sec[so + 11]) << 24))
                    b1: i64 = (acc_hi[i * 2 + 1] & 4294967295) ^ u32(i64(sec[so + 12]) | (i64(sec[so + 13]) << 8) | (i64(sec[so + 14]) << 16) | (i64(sec[so + 15]) << 24))
                    m00: u64 = u64(a0) * u64(b0)
                    m01: u64 = u64(a0) * u64(b1)
                    m10: u64 = u64(a1) * u64(b0)
                    m11: u64 = u64(a1) * u64(b1)
                    mid1: i64 = u32(m00 >> u64(32)) + u32(m01) + u32(m10)
                    mid2: i64 = u32(m01 >> u64(32)) + u32(m10 >> u64(32)) + ushr(mid1, 32) + u32(m11)
                    f0: i64 = u32(m00) ^ u32(mid2)
                    f1: i64 = u32(mid1) ^ u32(u32(m11 >> u64(32)) + ushr(mid2, 32))
                    sr: i64 = r0 + f0
                    r0 = u32(sr)
                    r1 = u32(r1 + f1 + ushr(sr, 32))
                r0 = u32(r0)
                r1 = u32(r1)
                r0 = u32(r0 ^ ushr(r1, 5))
                q00: u64 = u64(r0) * u64(0x9E3779F9)
                q01: u64 = u64(r0) * u64(0x16566791)
                q10: u64 = u64(r1) * u64(0x9E3779F9)
                r0 = u32(q00)
                r1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
                r0 = r0 ^ r1
                if which == 0:
                    h_lo0 = r0
                    h_lo1 = r1
                else:
                    h_hi0 = r0
                    h_hi1 = r1

        # Canonical big-endian 16-byte digest: high64 then low64
        out[0] = u8(ushr(h_hi1, 24) & 255)
        out[1] = u8(ushr(h_hi1, 16) & 255)
        out[2] = u8(ushr(h_hi1, 8) & 255)
        out[3] = u8(h_hi1 & 255)
        out[4] = u8(ushr(h_hi0, 24) & 255)
        out[5] = u8(ushr(h_hi0, 16) & 255)
        out[6] = u8(ushr(h_hi0, 8) & 255)
        out[7] = u8(h_hi0 & 255)
        out[8] = u8(ushr(h_lo1, 24) & 255)
        out[9] = u8(ushr(h_lo1, 16) & 255)
        out[10] = u8(ushr(h_lo1, 8) & 255)
        out[11] = u8(h_lo1 & 255)
        out[12] = u8(ushr(h_lo0, 24) & 255)
        out[13] = u8(ushr(h_lo0, 16) & 255)
        out[14] = u8(ushr(h_lo0, 8) & 255)
        out[15] = u8(h_lo0 & 255)
        return 16

    return stdlib_xxh3_128


@lru_cache(maxsize=1)
def get_chained_block_hash_xxh3_128_i32() -> Any:
    @verified
    def stdlib_chained_block_hash_xxh3_128_i32(
        tokens: Slice[i32],
        block_size: i64,
        num_blocks: i64,
        seed: Slice[u8],
        out: MutSlice[u8],
    ) -> i64:
        requires(block_size >= 1)
        requires(block_size <= 65536)
        requires(num_blocks >= 1)
        requires(num_blocks <= 1048576)
        requires(len(tokens) >= 1)
        requires(len(tokens) <= 100000000)
        requires(len(seed) == 16)
        requires(len(out) == num_blocks * 16)
        ensures(result >= 1)

        sec: LocalArray[u8, 192] = local_array(u8, 192)
        sec[0] = u8(0xB8)
        sec[1] = u8(0xFE)
        sec[2] = u8(0x6C)
        sec[3] = u8(0x39)
        sec[4] = u8(0x23)
        sec[5] = u8(0xA4)
        sec[6] = u8(0x4B)
        sec[7] = u8(0xBE)
        sec[8] = u8(0x7C)
        sec[9] = u8(0x01)
        sec[10] = u8(0x81)
        sec[11] = u8(0x2C)
        sec[12] = u8(0xF7)
        sec[13] = u8(0x21)
        sec[14] = u8(0xAD)
        sec[15] = u8(0x1C)
        sec[16] = u8(0xDE)
        sec[17] = u8(0xD4)
        sec[18] = u8(0x6D)
        sec[19] = u8(0xE9)
        sec[20] = u8(0x83)
        sec[21] = u8(0x90)
        sec[22] = u8(0x97)
        sec[23] = u8(0xDB)
        sec[24] = u8(0x72)
        sec[25] = u8(0x40)
        sec[26] = u8(0xA4)
        sec[27] = u8(0xA4)
        sec[28] = u8(0xB7)
        sec[29] = u8(0xB3)
        sec[30] = u8(0x67)
        sec[31] = u8(0x1F)
        sec[32] = u8(0xCB)
        sec[33] = u8(0x79)
        sec[34] = u8(0xE6)
        sec[35] = u8(0x4E)
        sec[36] = u8(0xCC)
        sec[37] = u8(0xC0)
        sec[38] = u8(0xE5)
        sec[39] = u8(0x78)
        sec[40] = u8(0x82)
        sec[41] = u8(0x5A)
        sec[42] = u8(0xD0)
        sec[43] = u8(0x7D)
        sec[44] = u8(0xCC)
        sec[45] = u8(0xFF)
        sec[46] = u8(0x72)
        sec[47] = u8(0x21)
        sec[48] = u8(0xB8)
        sec[49] = u8(0x08)
        sec[50] = u8(0x46)
        sec[51] = u8(0x74)
        sec[52] = u8(0xF7)
        sec[53] = u8(0x43)
        sec[54] = u8(0x24)
        sec[55] = u8(0x8E)
        sec[56] = u8(0xE0)
        sec[57] = u8(0x35)
        sec[58] = u8(0x90)
        sec[59] = u8(0xE6)
        sec[60] = u8(0x81)
        sec[61] = u8(0x3A)
        sec[62] = u8(0x26)
        sec[63] = u8(0x4C)
        sec[64] = u8(0x3C)
        sec[65] = u8(0x28)
        sec[66] = u8(0x52)
        sec[67] = u8(0xBB)
        sec[68] = u8(0x91)
        sec[69] = u8(0xC3)
        sec[70] = u8(0x00)
        sec[71] = u8(0xCB)
        sec[72] = u8(0x88)
        sec[73] = u8(0xD0)
        sec[74] = u8(0x65)
        sec[75] = u8(0x8B)
        sec[76] = u8(0x1B)
        sec[77] = u8(0x53)
        sec[78] = u8(0x2E)
        sec[79] = u8(0xA3)
        sec[80] = u8(0x71)
        sec[81] = u8(0x64)
        sec[82] = u8(0x48)
        sec[83] = u8(0x97)
        sec[84] = u8(0xA2)
        sec[85] = u8(0x0D)
        sec[86] = u8(0xF9)
        sec[87] = u8(0x4E)
        sec[88] = u8(0x38)
        sec[89] = u8(0x19)
        sec[90] = u8(0xEF)
        sec[91] = u8(0x46)
        sec[92] = u8(0xA9)
        sec[93] = u8(0xDE)
        sec[94] = u8(0xAC)
        sec[95] = u8(0xD8)
        sec[96] = u8(0xA8)
        sec[97] = u8(0xFA)
        sec[98] = u8(0x76)
        sec[99] = u8(0x3F)
        sec[100] = u8(0xE3)
        sec[101] = u8(0x9C)
        sec[102] = u8(0x34)
        sec[103] = u8(0x3F)
        sec[104] = u8(0xF9)
        sec[105] = u8(0xDC)
        sec[106] = u8(0xBB)
        sec[107] = u8(0xC7)
        sec[108] = u8(0xC7)
        sec[109] = u8(0x0B)
        sec[110] = u8(0x4F)
        sec[111] = u8(0x1D)
        sec[112] = u8(0x8A)
        sec[113] = u8(0x51)
        sec[114] = u8(0xE0)
        sec[115] = u8(0x4B)
        sec[116] = u8(0xCD)
        sec[117] = u8(0xB4)
        sec[118] = u8(0x59)
        sec[119] = u8(0x31)
        sec[120] = u8(0xC8)
        sec[121] = u8(0x9F)
        sec[122] = u8(0x7E)
        sec[123] = u8(0xC9)
        sec[124] = u8(0xD9)
        sec[125] = u8(0x78)
        sec[126] = u8(0x73)
        sec[127] = u8(0x64)
        sec[128] = u8(0xEA)
        sec[129] = u8(0xC5)
        sec[130] = u8(0xAC)
        sec[131] = u8(0x83)
        sec[132] = u8(0x34)
        sec[133] = u8(0xD3)
        sec[134] = u8(0xEB)
        sec[135] = u8(0xC3)
        sec[136] = u8(0xC5)
        sec[137] = u8(0x81)
        sec[138] = u8(0xA0)
        sec[139] = u8(0xFF)
        sec[140] = u8(0xFA)
        sec[141] = u8(0x13)
        sec[142] = u8(0x63)
        sec[143] = u8(0xEB)
        sec[144] = u8(0x17)
        sec[145] = u8(0x0D)
        sec[146] = u8(0xDD)
        sec[147] = u8(0x51)
        sec[148] = u8(0xB7)
        sec[149] = u8(0xF0)
        sec[150] = u8(0xDA)
        sec[151] = u8(0x49)
        sec[152] = u8(0xD3)
        sec[153] = u8(0x16)
        sec[154] = u8(0x55)
        sec[155] = u8(0x26)
        sec[156] = u8(0x29)
        sec[157] = u8(0xD4)
        sec[158] = u8(0x68)
        sec[159] = u8(0x9E)
        sec[160] = u8(0x2B)
        sec[161] = u8(0x16)
        sec[162] = u8(0xBE)
        sec[163] = u8(0x58)
        sec[164] = u8(0x7D)
        sec[165] = u8(0x47)
        sec[166] = u8(0xA1)
        sec[167] = u8(0xFC)
        sec[168] = u8(0x8F)
        sec[169] = u8(0xF8)
        sec[170] = u8(0xB8)
        sec[171] = u8(0xD1)
        sec[172] = u8(0x7A)
        sec[173] = u8(0xD0)
        sec[174] = u8(0x31)
        sec[175] = u8(0xCE)
        sec[176] = u8(0x45)
        sec[177] = u8(0xCB)
        sec[178] = u8(0x3A)
        sec[179] = u8(0x8F)
        sec[180] = u8(0x95)
        sec[181] = u8(0x16)
        sec[182] = u8(0x04)
        sec[183] = u8(0x28)
        sec[184] = u8(0xAF)
        sec[185] = u8(0xD7)
        sec[186] = u8(0xFB)
        sec[187] = u8(0xCA)
        sec[188] = u8(0xBB)
        sec[189] = u8(0x4B)
        sec[190] = u8(0x40)
        sec[191] = u8(0x7E)

        prev: LocalArray[u8, 16] = local_array(u8, 16)
        for j in range(0, 16):
            prev[j] = seed[j]
        msg: LocalArray[u8, 240] = local_array(u8, 240)
        stripe: LocalArray[u8, 64] = local_array(u8, 64)
        acc_lo: LocalArray[i64, 8] = local_array(i64, 8)
        acc_hi: LocalArray[i64, 8] = local_array(i64, 8)

        n_toks: i64 = len(tokens)
        msg_len: i64 = 16 + block_size * 4

        for blk_id in range(0, num_blocks):
            tok_base: i64 = blk_id * block_size
            h_lo0: i64 = 0
            h_lo1: i64 = 0
            h_hi0: i64 = 0
            h_hi1: i64 = 0

            if msg_len <= 240:
                for j in range(0, 16):
                    msg[j] = prev[j]
                for t in range(0, block_size):
                    idx_t: i64 = tok_base + t
                    tv: i64 = 0
                    if idx_t >= 0 and idx_t < n_toks:
                        tv = u32(i64(tokens[idx_t]))
                    mp: i64 = 16 + t * 4
                    if mp >= 0 and mp + 4 <= 240:
                        msg[mp] = u8(tv & 255)
                        msg[mp + 1] = u8(ushr(tv, 8) & 255)
                        msg[mp + 2] = u8(ushr(tv, 16) & 255)
                        msg[mp + 3] = u8(ushr(tv, 24) & 255)
                np0: u64 = u64(msg_len) * u64(0x85EBCA87)
                np1: u64 = u64(msg_len) * u64(0x9E3779B1)
                al0: i64 = u32(np0)
                al1: i64 = u32(u32(np0 >> u64(32)) + u32(np1))
                ah0: i64 = 0
                ah1: i64 = 0
                is_mid: i64 = 0
                n_iters: i64 = 1 + (msg_len - 1) // 32
                nb_rounds: i64 = msg_len // 32
                if msg_len > 128:
                    is_mid = 1
                    n_iters = nb_rounds + 1
                for r in range(0, n_iters):
                    al0 = u32(al0)
                    al1 = u32(al1)
                    ah0 = u32(ah0)
                    ah1 = u32(ah1)
                    if is_mid == 1 and r == 4:
                        al0 = u32(al0 ^ ushr(al1, 5))
                        q00: u64 = u64(al0) * u64(0x9E3779F9)
                        q01: u64 = u64(al0) * u64(0x16566791)
                        q10: u64 = u64(al1) * u64(0x9E3779F9)
                        al0 = u32(q00)
                        al1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
                        al0 = al0 ^ al1
                        ah0 = u32(ah0 ^ ushr(ah1, 5))
                        q00 = u64(ah0) * u64(0x9E3779F9)
                        q01 = u64(ah0) * u64(0x16566791)
                        q10 = u64(ah1) * u64(0x9E3779F9)
                        ah0 = u32(q00)
                        ah1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
                        ah0 = ah0 ^ ah1
                    o1: i64 = 0
                    o2: i64 = 0
                    so: i64 = 0
                    if is_mid == 0:
                        p: i64 = n_iters - 1 - r
                        o1 = p * 16
                        o2 = msg_len - (p + 1) * 16
                        so = p * 32
                    elif r < 4:
                        o1 = r * 32
                        o2 = r * 32 + 16
                        so = r * 32
                    elif r < nb_rounds:
                        o1 = r * 32
                        o2 = r * 32 + 16
                        so = 3 + (r - 4) * 32
                    else:
                        o1 = msg_len - 16
                        o2 = msg_len - 32
                        so = 103
                    if o1 >= 0 and o1 + 16 <= 240 and o2 >= 0 and o2 + 16 <= 240 and so >= 0 and so + 32 <= 192:
                        d1a0: i64 = u32(i64(msg[o1]) | (i64(msg[o1 + 1]) << 8) | (i64(msg[o1 + 2]) << 16) | (i64(msg[o1 + 3]) << 24))
                        d1a1: i64 = u32(i64(msg[o1 + 4]) | (i64(msg[o1 + 5]) << 8) | (i64(msg[o1 + 6]) << 16) | (i64(msg[o1 + 7]) << 24))
                        d1b0: i64 = u32(i64(msg[o1 + 8]) | (i64(msg[o1 + 9]) << 8) | (i64(msg[o1 + 10]) << 16) | (i64(msg[o1 + 11]) << 24))
                        d1b1: i64 = u32(i64(msg[o1 + 12]) | (i64(msg[o1 + 13]) << 8) | (i64(msg[o1 + 14]) << 16) | (i64(msg[o1 + 15]) << 24))
                        d2a0: i64 = u32(i64(msg[o2]) | (i64(msg[o2 + 1]) << 8) | (i64(msg[o2 + 2]) << 16) | (i64(msg[o2 + 3]) << 24))
                        d2a1: i64 = u32(i64(msg[o2 + 4]) | (i64(msg[o2 + 5]) << 8) | (i64(msg[o2 + 6]) << 16) | (i64(msg[o2 + 7]) << 24))
                        d2b0: i64 = u32(i64(msg[o2 + 8]) | (i64(msg[o2 + 9]) << 8) | (i64(msg[o2 + 10]) << 16) | (i64(msg[o2 + 11]) << 24))
                        d2b1: i64 = u32(i64(msg[o2 + 12]) | (i64(msg[o2 + 13]) << 8) | (i64(msg[o2 + 14]) << 16) | (i64(msg[o2 + 15]) << 24))
                        sa0: i64 = d1a0 ^ u32(i64(sec[so]) | (i64(sec[so + 1]) << 8) | (i64(sec[so + 2]) << 16) | (i64(sec[so + 3]) << 24))
                        sa1: i64 = d1a1 ^ u32(i64(sec[so + 4]) | (i64(sec[so + 5]) << 8) | (i64(sec[so + 6]) << 16) | (i64(sec[so + 7]) << 24))
                        sb0: i64 = d1b0 ^ u32(i64(sec[so + 8]) | (i64(sec[so + 9]) << 8) | (i64(sec[so + 10]) << 16) | (i64(sec[so + 11]) << 24))
                        sb1: i64 = d1b1 ^ u32(i64(sec[so + 12]) | (i64(sec[so + 13]) << 8) | (i64(sec[so + 14]) << 16) | (i64(sec[so + 15]) << 24))
                        m00: u64 = u64(sa0) * u64(sb0)
                        m01: u64 = u64(sa0) * u64(sb1)
                        m10: u64 = u64(sa1) * u64(sb0)
                        m11: u64 = u64(sa1) * u64(sb1)
                        mid1: i64 = u32(m00 >> u64(32)) + u32(m01) + u32(m10)
                        mid2: i64 = u32(m01 >> u64(32)) + u32(m10 >> u64(32)) + ushr(mid1, 32) + u32(m11)
                        f1_0: i64 = u32(m00) ^ u32(mid2)
                        f1_1: i64 = u32(mid1) ^ u32(u32(m11 >> u64(32)) + ushr(mid2, 32))
                        s_al: i64 = al0 + f1_0
                        al0 = u32(s_al)
                        al1 = u32(al1 + f1_1 + ushr(s_al, 32))
                        s_d2: i64 = d2a0 + d2b0
                        al0 = al0 ^ u32(s_d2)
                        al1 = al1 ^ u32(d2a1 + d2b1 + ushr(s_d2, 32))
                        sc0: i64 = d2a0 ^ u32(i64(sec[so + 16]) | (i64(sec[so + 17]) << 8) | (i64(sec[so + 18]) << 16) | (i64(sec[so + 19]) << 24))
                        sc1: i64 = d2a1 ^ u32(i64(sec[so + 20]) | (i64(sec[so + 21]) << 8) | (i64(sec[so + 22]) << 16) | (i64(sec[so + 23]) << 24))
                        sd0: i64 = d2b0 ^ u32(i64(sec[so + 24]) | (i64(sec[so + 25]) << 8) | (i64(sec[so + 26]) << 16) | (i64(sec[so + 27]) << 24))
                        sd1: i64 = d2b1 ^ u32(i64(sec[so + 28]) | (i64(sec[so + 29]) << 8) | (i64(sec[so + 30]) << 16) | (i64(sec[so + 31]) << 24))
                        m00 = u64(sc0) * u64(sd0)
                        m01 = u64(sc0) * u64(sd1)
                        m10 = u64(sc1) * u64(sd0)
                        m11 = u64(sc1) * u64(sd1)
                        mid1 = u32(m00 >> u64(32)) + u32(m01) + u32(m10)
                        mid2 = u32(m01 >> u64(32)) + u32(m10 >> u64(32)) + ushr(mid1, 32) + u32(m11)
                        f2_0: i64 = u32(m00) ^ u32(mid2)
                        f2_1: i64 = u32(mid1) ^ u32(u32(m11 >> u64(32)) + ushr(mid2, 32))
                        s_ah: i64 = ah0 + f2_0
                        ah0 = u32(s_ah)
                        ah1 = u32(ah1 + f2_1 + ushr(s_ah, 32))
                        s_d1: i64 = d1a0 + d1b0
                        ah0 = ah0 ^ u32(s_d1)
                        ah1 = ah1 ^ u32(d1a1 + d1b1 + ushr(s_d1, 32))
                al0 = u32(al0)
                al1 = u32(al1)
                ah0 = u32(ah0)
                ah1 = u32(ah1)
                s_lo: i64 = al0 + ah0
                rl0: i64 = u32(s_lo)
                rl1: i64 = u32(al1 + ah1 + ushr(s_lo, 32))
                rl0 = u32(rl0 ^ ushr(rl1, 5))
                q00 = u64(rl0) * u64(0x9E3779F9)
                q01 = u64(rl0) * u64(0x16566791)
                q10 = u64(rl1) * u64(0x9E3779F9)
                rl0 = u32(q00)
                rl1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
                rl0 = rl0 ^ rl1
                p1_00: u64 = u64(al0) * u64(0x85EBCA87)
                p1_01: u64 = u64(al0) * u64(0x9E3779B1)
                p1_10: u64 = u64(al1) * u64(0x85EBCA87)
                t1_0: i64 = u32(p1_00)
                t1_1: i64 = u32(u32(p1_00 >> u64(32)) + u32(p1_01) + u32(p1_10))
                p4_00: u64 = u64(ah0) * u64(0xC2B2AE63)
                p4_01: u64 = u64(ah0) * u64(0x85EBCA77)
                p4_10: u64 = u64(ah1) * u64(0xC2B2AE63)
                t4_0: i64 = u32(p4_00)
                t4_1: i64 = u32(u32(p4_00 >> u64(32)) + u32(p4_01) + u32(p4_10))
                p2_00: u64 = u64(msg_len) * u64(0x27D4EB4F)
                p2_01: u64 = u64(msg_len) * u64(0xC2B2AE3D)
                t2_0: i64 = u32(p2_00)
                t2_1: i64 = u32(u32(p2_00 >> u64(32)) + u32(p2_01))
                s_hi: i64 = t1_0 + t4_0 + t2_0
                rh0: i64 = u32(s_hi)
                rh1: i64 = u32(t1_1 + t4_1 + t2_1 + ushr(s_hi, 32))
                rh0 = u32(rh0 ^ ushr(rh1, 5))
                q00 = u64(rh0) * u64(0x9E3779F9)
                q01 = u64(rh0) * u64(0x16566791)
                q10 = u64(rh1) * u64(0x9E3779F9)
                rh0 = u32(q00)
                rh1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
                rh0 = rh0 ^ rh1
                neg_s: i64 = (rh0 ^ 4294967295) + 1
                h_hi0 = u32(neg_s)
                h_hi1 = u32((rh1 ^ 4294967295) + ushr(neg_s, 32))
                h_lo0 = rl0
                h_lo1 = rl1
            else:
                # Long block (block_size >= 57 -> msg_len >= 244): stream 64-byte stripes
                acc_lo[0] = 0xC2B2AE3D
                acc_hi[0] = 0
                acc_lo[1] = 0x85EBCA87
                acc_hi[1] = 0x9E3779B1
                acc_lo[2] = 0x27D4EB4F
                acc_hi[2] = 0xC2B2AE3D
                acc_lo[3] = 0x9E3779F9
                acc_hi[3] = 0x165667B1
                acc_lo[4] = 0xC2B2AE63
                acc_hi[4] = 0x85EBCA77
                acc_lo[5] = 0x85EBCA77
                acc_hi[5] = 0
                acc_lo[6] = 0x165667C5
                acc_hi[6] = 0x27D4EB2F
                acc_lo[7] = 0x9E3779B1
                acc_hi[7] = 0

                nb_blocks: i64 = (msg_len - 1) // 1024
                rem_bytes: i64 = (msg_len - 1) - nb_blocks * 1024
                nb_tail_stripes: i64 = 0
                if rem_bytes >= 0 and rem_bytes < 1024:
                    nb_tail_stripes = rem_bytes // 64
                total_stripes: i64 = nb_blocks * 16 + nb_tail_stripes + 1
                for st_idx in range(0, total_stripes):
                    is_last: i64 = 0
                    if st_idx == total_stripes - 1:
                        is_last = 1
                    byte_off: i64 = st_idx * 64
                    sec_off: i64 = (st_idx & 15) * 8
                    if is_last == 1:
                        byte_off = msg_len - 64
                        sec_off = 121
                    # Populate 64-byte stripe from prev[0..16] + tokens LE32
                    if byte_off == 0:
                        for j in range(0, 16):
                            stripe[j] = prev[j]
                        for wj in range(0, 12):
                            idx_t: i64 = tok_base + wj
                            tv: i64 = 0
                            if idx_t >= 0 and idx_t < n_toks:
                                tv = u32(i64(tokens[idx_t]))
                            stripe[16 + wj * 4] = u8(tv & 255)
                            stripe[16 + wj * 4 + 1] = u8(ushr(tv, 8) & 255)
                            stripe[16 + wj * 4 + 2] = u8(ushr(tv, 16) & 255)
                            stripe[16 + wj * 4 + 3] = u8(ushr(tv, 24) & 255)
                    elif byte_off >= 16 and byte_off <= msg_len:
                        tok_start: i64 = (byte_off - 16) // 4
                        for wj in range(0, 16):
                            idx_t: i64 = tok_base + tok_start + wj
                            tv: i64 = 0
                            if idx_t >= 0 and idx_t < n_toks:
                                tv = u32(i64(tokens[idx_t]))
                            stripe[wj * 4] = u8(tv & 255)
                            stripe[wj * 4 + 1] = u8(ushr(tv, 8) & 255)
                            stripe[wj * 4 + 2] = u8(ushr(tv, 16) & 255)
                            stripe[wj * 4 + 3] = u8(ushr(tv, 24) & 255)
                    if sec_off >= 0 and sec_off + 64 <= 192:
                        for i in range(0, 8):
                            dv_lo: i64 = u32(i64(stripe[i * 8]) | (i64(stripe[i * 8 + 1]) << 8) | (i64(stripe[i * 8 + 2]) << 16) | (i64(stripe[i * 8 + 3]) << 24))
                            dv_hi: i64 = u32(i64(stripe[i * 8 + 4]) | (i64(stripe[i * 8 + 5]) << 8) | (i64(stripe[i * 8 + 6]) << 16) | (i64(stripe[i * 8 + 7]) << 24))
                            soff: i64 = sec_off + i * 8
                            sv_lo: i64 = u32(i64(sec[soff]) | (i64(sec[soff + 1]) << 8) | (i64(sec[soff + 2]) << 16) | (i64(sec[soff + 3]) << 24))
                            sv_hi: i64 = u32(i64(sec[soff + 4]) | (i64(sec[soff + 5]) << 8) | (i64(sec[soff + 6]) << 16) | (i64(sec[soff + 7]) << 24))
                            dk_lo: i64 = dv_lo ^ sv_lo
                            dk_hi: i64 = dv_hi ^ sv_hi
                            prod: u64 = u64(dk_lo) * u64(dk_hi)
                            pr_lo: i64 = u32(prod)
                            pr_hi: i64 = u32(prod >> u64(32))
                            p_idx: i64 = i ^ 1
                            s1: i64 = (acc_lo[p_idx] & 4294967295) + dv_lo
                            acc_lo[p_idx] = u32(s1)
                            acc_hi[p_idx] = u32((acc_hi[p_idx] & 4294967295) + dv_hi + ushr(s1, 32))
                            s0: i64 = (acc_lo[i] & 4294967295) + pr_lo
                            acc_lo[i] = u32(s0)
                            acc_hi[i] = u32((acc_hi[i] & 4294967295) + pr_hi + ushr(s0, 32))
                    if is_last == 0 and (st_idx & 15) == 15 and st_idx < nb_blocks * 16:
                        for i in range(0, 8):
                            alo: i64 = acc_lo[i] & 4294967295
                            ahi: i64 = acc_hi[i] & 4294967295
                            xlo: i64 = u32(alo ^ ushr(ahi, 15))
                            xhi: i64 = ahi
                            koff: i64 = 128 + i * 8
                            klo: i64 = u32(i64(sec[koff]) | (i64(sec[koff + 1]) << 8) | (i64(sec[koff + 2]) << 16) | (i64(sec[koff + 3]) << 24))
                            khi: i64 = u32(i64(sec[koff + 4]) | (i64(sec[koff + 5]) << 8) | (i64(sec[koff + 6]) << 16) | (i64(sec[koff + 7]) << 24))
                            xlo = u32(xlo ^ klo)
                            xhi = u32(xhi ^ khi)
                            mp0: u64 = u64(xlo) * u64(2654435761)
                            mp1: u64 = u64(xhi) * u64(2654435761)
                            acc_lo[i] = u32(mp0)
                            acc_hi[i] = u32(u32(mp0 >> u64(32)) + u32(mp1))

                for which in range(0, 2):
                    ms_off: i64 = 11
                    r0: i64 = 0
                    r1: i64 = 0
                    if which == 0:
                        np0: u64 = u64(msg_len) * u64(0x85EBCA87)
                        np1: u64 = u64(msg_len) * u64(0x9E3779B1)
                        r0 = u32(np0)
                        r1 = u32(u32(np0 >> u64(32)) + u32(np1))
                    else:
                        ms_off = 117
                        np0 = u64(msg_len) * u64(0x27D4EB4F)
                        np1 = u64(msg_len) * u64(0xC2B2AE3D)
                        r0 = u32(np0) ^ 4294967295
                        r1 = u32(u32(np0 >> u64(32)) + u32(np1)) ^ 4294967295
                    for i in range(0, 4):
                        r0 = u32(r0)
                        r1 = u32(r1)
                        so: i64 = ms_off + i * 16
                        a0: i64 = (acc_lo[i * 2] & 4294967295) ^ u32(i64(sec[so]) | (i64(sec[so + 1]) << 8) | (i64(sec[so + 2]) << 16) | (i64(sec[so + 3]) << 24))
                        a1: i64 = (acc_hi[i * 2] & 4294967295) ^ u32(i64(sec[so + 4]) | (i64(sec[so + 5]) << 8) | (i64(sec[so + 6]) << 16) | (i64(sec[so + 7]) << 24))
                        b0: i64 = (acc_lo[i * 2 + 1] & 4294967295) ^ u32(i64(sec[so + 8]) | (i64(sec[so + 9]) << 8) | (i64(sec[so + 10]) << 16) | (i64(sec[so + 11]) << 24))
                        b1: i64 = (acc_hi[i * 2 + 1] & 4294967295) ^ u32(i64(sec[so + 12]) | (i64(sec[so + 13]) << 8) | (i64(sec[so + 14]) << 16) | (i64(sec[so + 15]) << 24))
                        m00: u64 = u64(a0) * u64(b0)
                        m01: u64 = u64(a0) * u64(b1)
                        m10: u64 = u64(a1) * u64(b0)
                        m11: u64 = u64(a1) * u64(b1)
                        mid1: i64 = u32(m00 >> u64(32)) + u32(m01) + u32(m10)
                        mid2: i64 = u32(m01 >> u64(32)) + u32(m10 >> u64(32)) + ushr(mid1, 32) + u32(m11)
                        f0: i64 = u32(m00) ^ u32(mid2)
                        f1: i64 = u32(mid1) ^ u32(u32(m11 >> u64(32)) + ushr(mid2, 32))
                        sr: i64 = r0 + f0
                        r0 = u32(sr)
                        r1 = u32(r1 + f1 + ushr(sr, 32))
                    r0 = u32(r0)
                    r1 = u32(r1)
                    r0 = u32(r0 ^ ushr(r1, 5))
                    q00: u64 = u64(r0) * u64(0x9E3779F9)
                    q01: u64 = u64(r0) * u64(0x16566791)
                    q10: u64 = u64(r1) * u64(0x9E3779F9)
                    r0 = u32(q00)
                    r1 = u32(u32(q00 >> u64(32)) + u32(q01) + u32(q10))
                    r0 = r0 ^ r1
                    if which == 0:
                        h_lo0 = r0
                        h_lo1 = r1
                    else:
                        h_hi0 = r0
                        h_hi1 = r1

            out_off: i64 = blk_id * 16
            p0: u8 = u8(ushr(h_hi1, 24) & 255)
            p1: u8 = u8(ushr(h_hi1, 16) & 255)
            p2: u8 = u8(ushr(h_hi1, 8) & 255)
            p3: u8 = u8(h_hi1 & 255)
            p4: u8 = u8(ushr(h_hi0, 24) & 255)
            p5: u8 = u8(ushr(h_hi0, 16) & 255)
            p6: u8 = u8(ushr(h_hi0, 8) & 255)
            p7: u8 = u8(h_hi0 & 255)
            p8: u8 = u8(ushr(h_lo1, 24) & 255)
            p9: u8 = u8(ushr(h_lo1, 16) & 255)
            p10: u8 = u8(ushr(h_lo1, 8) & 255)
            p11: u8 = u8(h_lo1 & 255)
            p12: u8 = u8(ushr(h_lo0, 24) & 255)
            p13: u8 = u8(ushr(h_lo0, 16) & 255)
            p14: u8 = u8(ushr(h_lo0, 8) & 255)
            p15: u8 = u8(h_lo0 & 255)
            prev[0] = p0
            prev[1] = p1
            prev[2] = p2
            prev[3] = p3
            prev[4] = p4
            prev[5] = p5
            prev[6] = p6
            prev[7] = p7
            prev[8] = p8
            prev[9] = p9
            prev[10] = p10
            prev[11] = p11
            prev[12] = p12
            prev[13] = p13
            prev[14] = p14
            prev[15] = p15
            out[out_off] = p0
            out[out_off + 1] = p1
            out[out_off + 2] = p2
            out[out_off + 3] = p3
            out[out_off + 4] = p4
            out[out_off + 5] = p5
            out[out_off + 6] = p6
            out[out_off + 7] = p7
            out[out_off + 8] = p8
            out[out_off + 9] = p9
            out[out_off + 10] = p10
            out[out_off + 11] = p11
            out[out_off + 12] = p12
            out[out_off + 13] = p13
            out[out_off + 14] = p14
            out[out_off + 15] = p15
        return num_blocks * 16

    return stdlib_chained_block_hash_xxh3_128_i32


def xxh3_128(data: Any) -> bytes:
    """Canonical XXH3-128 digest (16 bytes big-endian, seed=0, multi-arch SIMD lowered)."""
    out = bytearray(16)
    if np is not None:
        buf = (
            np.frombuffer(data, dtype=np.uint8)
            if isinstance(data, (bytes, bytearray, memoryview))
            else np.ascontiguousarray(data, dtype=np.uint8).ravel()
        )
        get_xxh3_128()(buf, memoryview(out))
        return bytes(out)
    mv = memoryview(data).cast("B")
    get_xxh3_128()(mv, memoryview(out))
    return bytes(out)


def chained_block_hash_xxh3_128_i32(
    tokens_i32: Any,
    block_size: int,
    seed_16: Optional[bytes] = None,
) -> Any:
    """Chained prefix-cache XXH3-128 over `num_blocks` of `block_size` i32 tokens in one verified call.

    For each block `b`, computes `out[b*16:(b+1)*16] = XXH3_128(prev_hash[16B] || block_tokens_le)`.
    Returns `np.ndarray` (`uint8`, length `num_blocks * 16`) when NumPy is installed, else `bytearray`.
    """
    bs = int(block_size)
    if bs < 1 or bs > 65536:
        raise ValueError(f"block_size must be in [1, 65536], got {bs}")
    if seed_16 is None:
        seed_bytes = b"\x00" * 16
    else:
        seed_bytes = bytes(seed_16)
        if len(seed_bytes) != 16:
            raise ValueError(f"seed_16 must be exactly 16 bytes, got {len(seed_bytes)}")

    if np is not None:
        tok_buf = np.ascontiguousarray(tokens_i32, dtype=np.int32).ravel()
        n_toks = int(tok_buf.size)
        if n_toks == 0:
            return np.empty(0, dtype=np.uint8)
        if n_toks % bs != 0:
            raise ValueError(f"len(tokens_i32)={n_toks} must be a multiple of block_size={bs}")
        num_blocks = n_toks // bs
        seed_arr = np.frombuffer(seed_bytes, dtype=np.uint8)
        out_arr = np.empty(num_blocks * 16, dtype=np.uint8)
        get_chained_block_hash_xxh3_128_i32()(tok_buf, bs, num_blocks, seed_arr, out_arr)
        return out_arr

    if isinstance(tokens_i32, array.array) and tokens_i32.typecode == "i":
        tok_mv = memoryview(tokens_i32)
    elif isinstance(tokens_i32, memoryview) and tokens_i32.format == "i":
        tok_mv = tokens_i32
    else:
        tok_mv = memoryview(array.array("i", tokens_i32))
    n_toks = len(tok_mv)
    if n_toks == 0:
        return bytearray(0)
    if n_toks % bs != 0:
        raise ValueError(f"len(tokens_i32)={n_toks} must be a multiple of block_size={bs}")
    num_blocks = n_toks // bs
    out_ba = bytearray(num_blocks * 16)
    get_chained_block_hash_xxh3_128_i32()(tok_mv, bs, num_blocks, memoryview(seed_bytes), memoryview(out_ba))
    return out_ba


from .jsonfmt import (  # noqa: E402
    format_f64_json,
    format_f64_json_array,
    format_i64_ascii,
    format_i64_json_array,
    render_tito_logprobs_json,
)
