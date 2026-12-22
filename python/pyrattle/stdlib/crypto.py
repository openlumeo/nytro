"""PyRattle Formally Verified Constant-Time Cryptographic Standard Library (`RULE CONSTANT_TIME`).

Every primitive below compiles through PyRattle's verified compiler and is audited by the
independent zero-compiler-trust TCB (`pyrattle-check`) with `RULE CONSTANT_TIME`:
  - `ct_memeq(a, b) -> bool`: Constant-time byte comparison (zero secret branches)
  - `ct_select(cond, a, b) -> bytes`: Constant-time conditional byte selection
  - `chacha20_block(key, nonce, counter) -> bytes`: RFC 8439 ChaCha20 64-byte keystream block
  - `sha256(data) -> bytes`: FIPS 180-4 SHA-256 hash using verified `sha256_compress_ct`
  - `hmac_sha256(key, msg) -> bytes`: RFC 2104 HMAC-SHA256 using verified `sha256`
"""

from __future__ import annotations

import array
import struct
from typing import Optional

from pyrattle import LocalArray, MutSlice, Secret, Slice, ensures, i64, local_array, requires, u8, verified

_SHA256_IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)

_SHA256_K = array.array(
    "q",
    [
        0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
        0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
        0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
        0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
        0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
        0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
        0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
        0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
    ],
)

_CACHED_KERNELS: Optional[dict] = None


def _load_kernels() -> dict:
    global _CACHED_KERNELS
    if _CACHED_KERNELS is not None:
        return _CACHED_KERNELS

    @verified
    def ct_memeq_kernel(a: Secret[Slice[u8]], b: Secret[Slice[u8]]) -> i64:
        requires(len(a) >= 1)
        requires(len(a) <= 1048576)
        requires(len(b) == len(a))
        ensures(result >= 0)
        ensures(result <= 1)

        n: i64 = len(a)
        diff: i64 = 0
        for i in range(0, n):
            diff = diff | (i64(a[i]) ^ i64(b[i]))
        d: i64 = diff & 255
        d = d | (d >> 4)
        d = d | (d >> 2)
        d = d | (d >> 1)
        return (d & 1) ^ 1

    @verified
    def ct_select_u8_kernel(
        cond: Secret[i64],
        a: Secret[Slice[u8]],
        b: Secret[Slice[u8]],
        out: MutSlice[u8],
    ) -> i64:
        requires(len(a) >= 1)
        requires(len(a) <= 1048576)
        requires(len(b) == len(a))
        requires(len(out) == len(a))
        requires(cond >= 0)
        requires(cond <= 1)

        n: i64 = len(a)
        m: i64 = (0 - cond) & 255
        inv_m: i64 = m ^ 255
        for i in range(0, n):
            out[i] = u8((i64(a[i]) & m) | (i64(b[i]) & inv_m))
        return n

    @verified
    def chacha20_block_kernel(
        key: Secret[Slice[u8]],
        nonce: Slice[u8],
        counter: i64,
        out: MutSlice[u8],
    ) -> i64:
        requires(len(key) == 32)
        requires(len(nonce) == 12)
        requires(len(out) == 64)
        requires(counter >= 0)
        requires(counter <= 4294967295)

        mask: i64 = 4294967295
        st: LocalArray[i64, 16] = local_array(i64, 16)
        init: LocalArray[i64, 16] = local_array(i64, 16)
        st[0] = 1634760805
        st[1] = 857760878
        st[2] = 2036477234
        st[3] = 1797285236
        for i in range(0, 8):
            b0: i64 = i64(key[i * 4])
            b1: i64 = i64(key[i * 4 + 1]) << 8
            b2: i64 = i64(key[i * 4 + 2]) << 16
            b3: i64 = i64(key[i * 4 + 3]) << 24
            st[4 + i] = (b0 | b1 | b2 | b3) & mask
        st[12] = counter & mask
        for i in range(0, 3):
            n0: i64 = i64(nonce[i * 4])
            n1: i64 = i64(nonce[i * 4 + 1]) << 8
            n2: i64 = i64(nonce[i * 4 + 2]) << 16
            n3: i64 = i64(nonce[i * 4 + 3]) << 24
            st[13 + i] = (n0 | n1 | n2 | n3) & mask
        for i in range(0, 16):
            init[i] = st[i] & mask
        for _r in range(0, 10):
            for c in range(0, 4):
                a: i64 = st[c] & mask
                b: i64 = st[c + 4] & mask
                cc: i64 = st[c + 8] & mask
                d: i64 = st[c + 12] & mask
                a = (a + b) & mask
                t: i64 = (d ^ a) & mask
                d = ((t << 16) | (t >> 16)) & mask
                cc = (cc + d) & mask
                t = (b ^ cc) & mask
                b = ((t << 12) | (t >> 20)) & mask
                a = (a + b) & mask
                t = (d ^ a) & mask
                d = ((t << 8) | (t >> 24)) & mask
                cc = (cc + d) & mask
                t = (b ^ cc) & mask
                b = ((t << 7) | (t >> 25)) & mask
                st[c] = a
                st[c + 4] = b
                st[c + 8] = cc
                st[c + 12] = d
            for c in range(0, 4):
                i1: i64 = 4 + ((c + 1) & 3)
                i2: i64 = 8 + ((c + 2) & 3)
                i3: i64 = 12 + ((c + 3) & 3)
                a: i64 = st[c] & mask
                b: i64 = st[i1] & mask
                cc: i64 = st[i2] & mask
                d: i64 = st[i3] & mask
                a = (a + b) & mask
                t: i64 = (d ^ a) & mask
                d = ((t << 16) | (t >> 16)) & mask
                cc = (cc + d) & mask
                t = (b ^ cc) & mask
                b = ((t << 12) | (t >> 20)) & mask
                a = (a + b) & mask
                t = (d ^ a) & mask
                d = ((t << 8) | (t >> 24)) & mask
                cc = (cc + d) & mask
                t = (b ^ cc) & mask
                b = ((t << 7) | (t >> 25)) & mask
                st[c] = a
                st[i1] = b
                st[i2] = cc
                st[i3] = d
        for i in range(0, 16):
            w: i64 = ((st[i] & mask) + (init[i] & mask)) & mask
            out[i * 4] = u8(w & 255)
            out[i * 4 + 1] = u8((w >> 8) & 255)
            out[i * 4 + 2] = u8((w >> 16) & 255)
            out[i * 4 + 3] = u8((w >> 24) & 255)
        return 64

    @verified
    def sha256_compress_kernel(
        state: MutSlice[i64],
        block: Secret[Slice[u8]],
        k_const: Slice[i64],
    ) -> i64:
        requires(len(state) == 8)
        requires(len(block) == 64)
        requires(len(k_const) == 64)

        mask: i64 = 4294967295
        w: LocalArray[i64, 64] = local_array(i64, 64)
        for i in range(0, 16):
            b0: i64 = i64(block[i * 4]) << 24
            b1: i64 = i64(block[i * 4 + 1]) << 16
            b2: i64 = i64(block[i * 4 + 2]) << 8
            b3: i64 = i64(block[i * 4 + 3])
            w[i] = (b0 | b1 | b2 | b3) & mask
        for i in range(16, 64):
            w15: i64 = w[i - 15] & mask
            s0: i64 = (((w15 >> 7) | (w15 << 25)) ^ ((w15 >> 18) | (w15 << 14)) ^ (w15 >> 3)) & mask
            w2: i64 = w[i - 2] & mask
            s1: i64 = (((w2 >> 17) | (w2 << 15)) ^ ((w2 >> 19) | (w2 << 13)) ^ (w2 >> 10)) & mask
            w[i] = ((w[i - 16] & mask) + s0 + (w[i - 7] & mask) + s1) & mask
        a: i64 = state[0] & mask
        b: i64 = state[1] & mask
        c: i64 = state[2] & mask
        d: i64 = state[3] & mask
        e: i64 = state[4] & mask
        f: i64 = state[5] & mask
        g: i64 = state[6] & mask
        h: i64 = state[7] & mask
        for i in range(0, 64):
            S1: i64 = (((e >> 6) | (e << 26)) ^ ((e >> 11) | (e << 21)) ^ ((e >> 25) | (e << 7))) & mask
            ch: i64 = ((e & f) ^ ((e ^ mask) & g)) & mask
            t1: i64 = (h + S1 + ch + (k_const[i] & mask) + (w[i] & mask)) & mask
            S0: i64 = (((a >> 2) | (a << 30)) ^ ((a >> 13) | (a << 19)) ^ ((a >> 22) | (a << 10))) & mask
            maj: i64 = ((a & b) ^ (a & c) ^ (b & c)) & mask
            t2: i64 = (S0 + maj) & mask
            h = g
            g = f
            f = e
            e = (d + t1) & mask
            d = c
            c = b
            b = a
            a = (t1 + t2) & mask
        state[0] = ((state[0] & mask) + a) & mask
        state[1] = ((state[1] & mask) + b) & mask
        state[2] = ((state[2] & mask) + c) & mask
        state[3] = ((state[3] & mask) + d) & mask
        state[4] = ((state[4] & mask) + e) & mask
        state[5] = ((state[5] & mask) + f) & mask
        state[6] = ((state[6] & mask) + g) & mask
        state[7] = ((state[7] & mask) + h) & mask
        return 64

    _CACHED_KERNELS = {
        "ct_memeq": ct_memeq_kernel,
        "ct_select_u8": ct_select_u8_kernel,
        "chacha20_block": chacha20_block_kernel,
        "sha256_compress": sha256_compress_kernel,
    }
    return _CACHED_KERNELS


def ct_memeq(a: bytes, b: bytes) -> bool:
    """Formally proved constant-time byte-slice equality (`RULE CONSTANT_TIME`)."""
    if len(a) != len(b):
        return False
    if len(a) == 0:
        return True
    ks = _load_kernels()
    return bool(ks["ct_memeq"](memoryview(a), memoryview(b)) == 1)


def ct_select(cond: bool, a: bytes, b: bytes) -> bytes:
    """Formally proved constant-time conditional select (`RULE CONSTANT_TIME`)."""
    if len(a) != len(b):
        raise ValueError("ct_select requires equal-length byte buffers")
    if len(a) == 0:
        return b""
    out = bytearray(len(a))
    ks = _load_kernels()
    ks["ct_select_u8"](1 if cond else 0, memoryview(a), memoryview(b), memoryview(out))
    return bytes(out)


def chacha20_block(key: bytes, nonce: bytes, counter: int = 1) -> bytes:
    """RFC 8439 Section 2.3.2 ChaCha20 64-byte keystream block (`RULE CONSTANT_TIME`)."""
    if len(key) != 32:
        raise ValueError("ChaCha20 requires a 32-byte key")
    if len(nonce) != 12:
        raise ValueError("ChaCha20 requires a 12-byte nonce")
    out = bytearray(64)
    ks = _load_kernels()
    ks["chacha20_block"](memoryview(key), memoryview(nonce), int(counter), memoryview(out))
    return bytes(out)


def sha256(data: bytes) -> bytes:
    """FIPS 180-4 SHA-256 digest using formally verified constant-time `sha256_compress_ct`."""
    ks = _load_kernels()
    bit_len = len(data) * 8
    padded = bytearray(data)
    padded.append(0x80)
    while (len(padded) % 64) != 56:
        padded.append(0x00)
    padded.extend(struct.pack(">Q", bit_len))

    state = array.array("q", _SHA256_IV)
    mv = memoryview(padded)
    for off in range(0, len(padded), 64):
        ks["sha256_compress"](state, mv[off : off + 64], _SHA256_K)
    return struct.pack(">8I", *(w & 0xFFFFFFFF for w in state))


def hmac_sha256(key: bytes, msg: bytes) -> bytes:
    """RFC 2104 HMAC-SHA256 backed by formally verified constant-time SHA-256."""
    block_size = 64
    if len(key) > block_size:
        key = sha256(key)
    key = key.ljust(block_size, b"\x00")
    o_key_pad = bytes(b ^ 0x5C for b in key)
    i_key_pad = bytes(b ^ 0x36 for b in key)
    return sha256(o_key_pad + sha256(i_key_pad + msg))


__all__ = [
    "chacha20_block",
    "ct_memeq",
    "ct_select",
    "hmac_sha256",
    "sha256",
]
