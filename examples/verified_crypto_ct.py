"""PyRattle v3.0.0 Formally Verified Constant-Time Cryptographic Primitives (`RULE CONSTANT_TIME`).

Every kernel in this module declares `Secret[...]` parameters and is mathematically proved by
both PyRattle's verifier AND the independent zero-compiler-trust TCB (`pyrattle-check`) to have:
  1. ZERO secret-dependent branches or loop bounds (`if` / `while` / `for` — branch-timing free),
  2. ZERO secret-dependent memory/table indices (`buf[idx]` — cache-timing / S-box side-channel free),
  3. ZERO secret-dependent hardware divisions or remainders (`/` / `//` / `%`), AND
  4. ZERO out-of-bounds memory accesses, ZERO signed integer overflows, and guaranteed termination.

Primitives included:
  - `ct_memeq`: Constant-time byte-slice equality (returns 1 iff equal, 0 otherwise)
  - `ct_select_u8`: Constant-time conditional byte-slice select (`cond=1 -> a`, `cond=0 -> b`)
  - `chacha20_block_ct`: Full RFC 8439 Section 2.3.2 ChaCha20 64-byte keystream block (20 rounds)
  - `sha256_compress_ct`: Full FIPS 180-4 SHA-256 64-round compression function
"""

from pyrattle import LocalArray, MutSlice, Secret, Slice, ensures, i64, local_array, requires, u8, verified


@verified
def ct_memeq(a: Secret[Slice[u8]], b: Secret[Slice[u8]]) -> i64:
    """Constant-time byte equality: returns 1 iff `a == b`, 0 otherwise, with zero secret branches."""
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
def ct_select_u8(
    cond: Secret[i64],
    a: Secret[Slice[u8]],
    b: Secret[Slice[u8]],
    out: MutSlice[u8],
) -> i64:
    """Constant-time branchless byte-slice select: `out[i] = a[i]` if `cond == 1` else `b[i]`."""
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
def chacha20_block_ct(
    key: Secret[Slice[u8]],
    nonce: Slice[u8],
    counter: i64,
    out: MutSlice[u8],
) -> i64:
    """RFC 8439 Section 2.3.2 constant-time ChaCha20 block function (32-byte key, 12-byte nonce -> 64-byte block)."""
    requires(len(key) == 32)
    requires(len(nonce) == 12)
    requires(len(out) == 64)
    requires(counter >= 0)
    requires(counter <= 4294967295)

    mask: i64 = 4294967295
    st: LocalArray[i64, 16] = local_array(i64, 16)
    init: LocalArray[i64, 16] = local_array(i64, 16)

    # "expand 32-byte k"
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

    # 10 double-rounds = 20 ChaCha rounds (4 column + 4 diagonal quarter-rounds)
    for _r in range(0, 10):
        # Column quarter-rounds: (0,4,8,12), (1,5,9,13), (2,6,10,14), (3,7,11,15)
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

        # Diagonal quarter-rounds: (0,5,10,15), (1,6,11,12), (2,7,8,13), (3,4,9,14)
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
def sha256_compress_ct(
    state: MutSlice[i64],
    block: Secret[Slice[u8]],
    k_const: Slice[i64],
) -> i64:
    """FIPS 180-4 constant-time SHA-256 64-round compression function over one 64-byte message block."""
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
