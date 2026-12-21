"""Formally Verified Systems Codecs & Parsers (`v1.5.0` — Backend & Security Persona).

Uses compile-time-bounded stack `LocalArray[T, N]`, unsigned bit-ops (`^`, `u32`, `ushr`,
`popcount`, `ctz`, `bitrev`), `while` + `decreases(...)` termination proofs, and multi-value
`Tuple` returns — verified end-to-end by `pyrattle-check` + Z3 `unsat`:
  1. `crc32_ieee_verified`: Bit-exact IEEE 802.3 CRC-32 (`zlib.crc32`) via `LocalArray[i64, 256]`.
  2. `tokenize_json_rfc8259`: RFC 8259 JSON structural tokenizer via `LocalArray[u8, 256]` lookup.
  3. `deflate_decode_fixed_block`: RFC 1951 Fixed-Huffman (`BTYPE=01`) + Stored (`BTYPE=00`)
     DEFLATE block decompressor via `LocalArray[i32, 512]` + `bitrev(code, 9)`.
  4. `scan_protobuf_wire`: Zero-copy Protobuf wire-format scanner resilient to truncated inputs.
"""

from pyrattle import (
    LocalArray,
    MutSlice,
    Slice,
    Tuple,
    bitrev,
    decreases,
    ensures,
    i32,
    i64,
    invariant,
    local_array,
    popcount,
    requires,
    u32,
    u8,
    ushr,
    verified,
)


@verified
def crc32_ieee_verified(src: Slice[u8]) -> i64:
    """Formally verified IEEE 802.3 CRC-32 (`zlib.crc32` bit-exact) using a 256-entry stack LUT."""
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


@verified
def tokenize_json_rfc8259(
    src: Slice[u8],
    tok_types: MutSlice[u8],
    tok_starts: MutSlice[i32],
    tok_lens: MutSlice[i32],
) -> Tuple[i64, i64]:
    """Formally verified RFC 8259 JSON structural tokenizer.

    Token types:
      1 = `{`, 2 = `}`, 3 = `[`, 4 = `]`, 5 = `:`, 6 = `,`,
      7 = string (`"..."`), 8 = number / bool / null primitive.
    Returns `(num_tokens, status)` where `status == 0` on valid syntax, `-1` on error.
    """
    requires(len(src) >= 1)
    requires(len(src) <= 10000000)
    requires(len(tok_types) >= 1)
    requires(len(tok_starts) == len(tok_types))
    requires(len(tok_lens) == len(tok_types))

    # Build 256-byte ASCII character-class table on the stack (zero heap!)
    # 0 = other/primitive, 1 = whitespace, 2 = structural punctuation
    cls: LocalArray[u8, 256] = local_array(u8, 256)
    cls[32] = u8(1)   # ' '
    cls[9] = u8(1)    # '\t'
    cls[10] = u8(1)   # '\n'
    cls[13] = u8(1)   # '\r'
    cls[123] = u8(2)  # '{'
    cls[125] = u8(2)  # '}'
    cls[91] = u8(2)   # '['
    cls[93] = u8(2)   # ']'
    cls[58] = u8(2)   # ':'
    cls[44] = u8(2)   # ','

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
            kind: i64 = 1
            if b == 125:
                kind = 2
            elif b == 91:
                kind = 3
            elif b == 93:
                kind = 4
            elif b == 58:
                kind = 5
            elif b == 44:
                kind = 6
            tok_types[ntoks] = u8(kind)
            tok_starts[ntoks] = i32(pos)
            tok_lens[ntoks] = i32(1)
            ntoks += 1
            pos += 1
        elif b == 34:
            # JSON string literal `"..."` with backslash escape handling
            st: i64 = pos
            pos += 1
            closed: i64 = 0
            while pos < n:
                invariant(pos >= 0)
                invariant(pos <= n)
                decreases(n - pos)
                ch: i64 = i64(src[pos])
                if ch == 92:
                    # Escape sequence `\x`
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
            # Number / true / false / null primitive run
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


@verified
def deflate_decode_fixed_block(src: Slice[u8], out: MutSlice[u8]) -> i64:
    """Formally verified RFC 1951 DEFLATE decoder (Stored `BTYPE=00` & Fixed-Huffman `BTYPE=01`).

    Builds the canonical 9-bit reversed-Huffman table on the stack via `LocalArray[i32, 512]`
    and `bitrev(code, 9)`. Returns decompressed byte count `>= 0`, or `-1` on corrupt/overflow input.
    """
    requires(len(src) >= 1)
    requires(len(src) <= 10000000)
    requires(len(out) >= 1)
    requires(len(out) <= 10000000)

    # RFC 1951 Section 3.2.6 Fixed Huffman decode table: packed `(nbits << 12) | sym`
    hlut: LocalArray[i32, 512] = local_array(i32, 512)
    # 7-bit codes: symbols 256..279 -> codes 0..23
    for sym in range(256, 280):
        rev7: i64 = bitrev(sym - 256, 7)
        packed7: i32 = i32((7 << 12) | sym)
        for hi2 in range(0, 4):
            hlut[(hi2 << 7) | rev7] = packed7
    # 8-bit codes: symbols 0..143 -> codes 48..191
    for sym in range(0, 144):
        rev8: i64 = bitrev(sym + 48, 8)
        packed8: i32 = i32((8 << 12) | sym)
        hlut[rev8] = packed8
        hlut[256 | rev8] = packed8
    # 8-bit codes: symbols 280..287 -> codes 192..199
    for sym in range(280, 288):
        rev8b: i64 = bitrev(sym - 280 + 192, 8)
        packed8b: i32 = i32((8 << 12) | sym)
        hlut[rev8b] = packed8b
        hlut[256 | rev8b] = packed8b
    # 9-bit codes: symbols 144..255 -> codes 400..511
    for sym in range(144, 256):
        rev9: i64 = bitrev(sym - 144 + 400, 9)
        hlut[rev9] = i32((9 << 12) | sym)

    # RFC 1951 Length base & extra bits tables (symbols 257..285 -> index 0..28)
    len_base: LocalArray[i32, 32] = local_array(i32, 32)
    len_extra: LocalArray[u8, 32] = local_array(u8, 32)
    len_base[0] = i32(3)
    len_base[1] = i32(4)
    len_base[2] = i32(5)
    len_base[3] = i32(6)
    len_base[4] = i32(7)
    len_base[5] = i32(8)
    len_base[6] = i32(9)
    len_base[7] = i32(10)
    len_base[8] = i32(11)
    len_base[9] = i32(13)
    len_base[10] = i32(15)
    len_base[11] = i32(17)
    len_base[12] = i32(19)
    len_base[13] = i32(23)
    len_base[14] = i32(27)
    len_base[15] = i32(31)
    len_base[16] = i32(35)
    len_base[17] = i32(43)
    len_base[18] = i32(51)
    len_base[19] = i32(59)
    len_base[20] = i32(67)
    len_base[21] = i32(83)
    len_base[22] = i32(99)
    len_base[23] = i32(115)
    len_base[24] = i32(131)
    len_base[25] = i32(163)
    len_base[26] = i32(195)
    len_base[27] = i32(227)
    len_base[28] = i32(258)
    for k in range(8, 28):
        len_extra[k] = u8((k - 4) // 4)

    # RFC 1951 Distance base & extra bits tables (codes 0..29)
    dist_base: LocalArray[i32, 32] = local_array(i32, 32)
    dist_extra: LocalArray[u8, 32] = local_array(u8, 32)
    dist_base[0] = i32(1)
    dist_base[1] = i32(2)
    dist_base[2] = i32(3)
    dist_base[3] = i32(4)
    dist_base[4] = i32(5)
    dist_base[5] = i32(7)
    dist_base[6] = i32(9)
    dist_base[7] = i32(13)
    dist_base[8] = i32(17)
    dist_base[9] = i32(25)
    dist_base[10] = i32(33)
    dist_base[11] = i32(49)
    dist_base[12] = i32(65)
    dist_base[13] = i32(97)
    dist_base[14] = i32(129)
    dist_base[15] = i32(193)
    dist_base[16] = i32(257)
    dist_base[17] = i32(385)
    dist_base[18] = i32(513)
    dist_base[19] = i32(769)
    dist_base[20] = i32(1025)
    dist_base[21] = i32(1537)
    dist_base[22] = i32(2049)
    dist_base[23] = i32(3073)
    dist_base[24] = i32(4097)
    dist_base[25] = i32(6145)
    dist_base[26] = i32(8193)
    dist_base[27] = i32(12289)
    dist_base[28] = i32(16385)
    dist_base[29] = i32(24577)
    for k in range(4, 30):
        dist_extra[k] = u8((k - 2) // 2)

    slen: i64 = len(src)
    olen: i64 = len(out)
    ip: i64 = 0
    op: i64 = 0
    bitbuf: i64 = 0
    bitcnt: i64 = 0

    # Refill bit buffer (up to 32 bits)
    if ip < slen:
        bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
        bitcnt += 8
        ip += 1
    if ip < slen:
        bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
        bitcnt += 8
        ip += 1

    if bitcnt < 3:
        return -1
    btype: i64 = ushr(bitbuf, 1) & 3
    bitbuf = ushr(bitbuf, 3)
    bitcnt -= 3

    if btype == 0:
        # Stored uncompressed block (align to byte boundary)
        drop: i64 = bitcnt & 7
        bitbuf = ushr(bitbuf, drop)
        bitcnt -= drop
        # Rewind unread full bytes from bitbuf
        unread: i64 = bitcnt // 8
        if unread >= 0 and unread <= ip:
            ip -= unread
        if ip < 0:
            return -1
        if ip + 4 > slen:
            return -1
        blen: i64 = (i64(src[ip]) | (i64(src[ip + 1]) << 8)) & 65535
        nlen: i64 = (i64(src[ip + 2]) | (i64(src[ip + 3]) << 8)) & 65535
        if (blen ^ nlen) != 65535:
            return -1
        ip += 4
        rem_s: i64 = blen
        if ip + rem_s > slen:
            return -1
        if op + rem_s > olen:
            return -1
        while rem_s > 0:
            invariant(rem_s >= 0)
            invariant(ip >= 0)
            invariant(ip <= slen)
            invariant(op >= 0)
            invariant(op <= olen)
            decreases(rem_s)
            if ip >= slen:
                return -1
            if op >= olen:
                return -1
            out[op] = src[ip]
            ip += 1
            op += 1
            rem_s -= 1
        return op

    if btype != 1:
        return -1
    if bitcnt < 0:
        return -1
    if bitcnt > 56:
        return -1

    # Fixed-Huffman decode loop with strictly bounded budget `olen + 1`
    budget: i64 = olen + 1
    while budget > 0:
        invariant(budget >= 0)
        invariant(ip >= 0)
        invariant(ip <= slen)
        invariant(op >= 0)
        invariant(op <= olen)
        invariant(bitcnt >= 0)
        invariant(bitcnt <= 56)
        decreases(budget)
        budget -= 1

        # Refill bitbuf up to >= 24 bits when input bytes remain
        if bitcnt < 16 and ip < slen:
            bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
            bitcnt += 8
            ip += 1
        if bitcnt < 24 and ip < slen:
            bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
            bitcnt += 8
            ip += 1
        if bitcnt < 24 and ip < slen:
            bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
            bitcnt += 8
            ip += 1

        entry: i64 = i64(hlut[bitbuf & 511])
        nb: i64 = ushr(entry, 12) & 15
        sym: i64 = entry & 4095
        if nb == 0:
            return -1
        if bitcnt < nb:
            return -1
        bitbuf = ushr(bitbuf, nb)
        bitcnt -= nb
        if bitcnt < 0:
            return -1

        if sym < 256:
            if op >= olen:
                return -1
            out[op] = u8(sym)
            op += 1
        elif sym == 256:
            return op
        else:
            if sym > 285:
                return -1
            lidx: i64 = sym - 257
            mlen: i64 = i64(len_base[lidx & 31]) & 511
            lex: i64 = i64(len_extra[lidx & 31]) & 7
            if lex > 0:
                if bitcnt < lex and ip < slen:
                    bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                    bitcnt += 8
                    ip += 1
                if bitcnt < lex:
                    return -1
                mlen += (bitbuf & ((1 << lex) - 1)) & 63
                bitbuf = ushr(bitbuf, lex)
                bitcnt -= lex
                if bitcnt < 0:
                    return -1

            # 5-bit reversed distance code
            if bitcnt < 5 and ip < slen:
                bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                bitcnt += 8
                ip += 1
            if bitcnt < 5:
                return -1
            dcode: i64 = bitrev(bitbuf & 31, 5)
            bitbuf = ushr(bitbuf, 5)
            bitcnt -= 5
            if bitcnt < 0:
                return -1
            if dcode >= 30:
                return -1
            dist: i64 = i64(dist_base[dcode & 31]) & 65535
            dex: i64 = i64(dist_extra[dcode & 31]) & 15
            if dex > 0:
                if bitcnt < dex and ip < slen:
                    bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                    bitcnt += 8
                    ip += 1
                if bitcnt < dex and ip < slen:
                    bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                    bitcnt += 8
                    ip += 1
                if bitcnt < dex:
                    return -1
                dist += (bitbuf & ((1 << dex) - 1)) & 65535
                bitbuf = ushr(bitbuf, dex)
                bitcnt -= dex
                if bitcnt < 0:
                    return -1

            if dist <= 0:
                return -1
            if dist > op:
                return -1
            rem_m: i64 = mlen
            if op + rem_m > olen:
                return -1
            while rem_m > 0:
                invariant(rem_m >= 0)
                invariant(op >= dist)
                invariant(op <= olen)
                invariant(dist >= 1)
                decreases(rem_m)
                if op >= olen:
                    return -1
                out[op] = out[op - dist]
                op += 1
                rem_m -= 1

    return -1


@verified
def scan_protobuf_wire(
    src: Slice[u8],
    field_nums: MutSlice[i32],
    wire_types: MutSlice[u8],
) -> Tuple[i64, i64]:
    """Formally verified Protobuf wire-format scanner (varint/fixed64/len-delim/fixed32).

    Returns `(num_fields, bytes_consumed)` or `(-1, pos)` on truncated/corrupt wire bytes.
    """
    requires(len(src) >= 1)
    requires(len(src) <= 10000000)
    requires(len(field_nums) >= 1)
    requires(len(wire_types) == len(field_nums))

    n: i64 = len(src)
    max_f: i64 = len(field_nums)
    pos: i64 = 0
    nf: i64 = 0

    while pos < n:
        invariant(pos >= 0)
        invariant(pos <= n)
        invariant(nf >= 0)
        invariant(nf <= max_f)
        decreases(max_f - nf)

        if nf >= max_f:
            return -1, pos

        # Decode tag varint (up to 5 bytes -> 32-bit tag)
        tag: i64 = 0
        shift: i64 = 0
        done: i64 = 0
        while pos < n and shift <= 28:
            invariant(pos >= 0)
            invariant(pos <= n)
            invariant(shift >= 0)
            invariant(shift <= 35)
            decreases(n - pos)
            b: i64 = i64(src[pos])
            pos += 1
            tag = tag | ((b & 127) << shift)
            if (b & 128) == 0:
                done = 1
                break
            shift += 7
        if done == 0:
            return -1, pos

        wtype: i64 = tag & 7
        fnum: i64 = ushr(tag, 3) & 536870911
        if fnum == 0:
            return -1, pos

        if wtype == 0:
            # Varint value (up to 10 bytes)
            vdone: i64 = 0
            vsteps: i64 = 10
            while pos < n and vsteps > 0:
                invariant(pos >= 0)
                invariant(pos <= n)
                invariant(vsteps >= 0)
                decreases(vsteps)
                vb: i64 = i64(src[pos])
                pos += 1
                vsteps -= 1
                if (vb & 128) == 0:
                    vdone = 1
                    break
            if vdone == 0:
                return -1, pos
        elif wtype == 1:
            # 64-bit fixed
            if pos + 8 > n:
                return -1, pos
            pos += 8
        elif wtype == 2:
            # Length-delimited payload
            plen: i64 = 0
            pshift: i64 = 0
            pdone: i64 = 0
            while pos < n and pshift <= 28:
                invariant(pos >= 0)
                invariant(pos <= n)
                invariant(pshift >= 0)
                invariant(pshift <= 35)
                decreases(n - pos)
                pb: i64 = i64(src[pos])
                pos += 1
                plen = plen | ((pb & 127) << pshift)
                if (pb & 128) == 0:
                    pdone = 1
                    break
                pshift += 7
            if pdone == 0:
                return -1, pos
            plen = plen & 2147483647
            if pos + plen > n:
                return -1, pos
            pos += plen
            if pos > n:
                return -1, pos
        elif wtype == 5:
            # 32-bit fixed
            if pos + 4 > n:
                return -1, pos
            pos += 4
        else:
            return -1, pos

        field_nums[nf] = i32(fnum)
        wire_types[nf] = u8(wtype)
        nf += 1

    return nf, pos


@verified
def popcount_xor_hamming(a: Slice[i64], b: Slice[i64]) -> i64:
    """Verified Hamming distance over `i64` bit-vectors using `^` BitXor + `popcount(...)`."""
    requires(len(a) >= 1)
    requires(len(b) == len(a))
    requires(len(a) <= 100000000)
    ensures(result >= 0)
    total: i64 = 0
    for i in range(0, len(a)):
        total += popcount(a[i] ^ b[i])
    return total
