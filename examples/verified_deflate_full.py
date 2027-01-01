"""Full Formally Verified RFC 1951 Dynamic-Huffman DEFLATE + RFC 1950 zlib + RFC 1952 gzip
Decompressor (`v2.0.0` — Option A Flagship Backend/Security Showcase).

Zero-heap, bounds-elided, termination-proved, Z3-closed decompressor written in everyday
`@verified` Python using `LocalArray[T, N]`, `while` + `decreases(...)`, and unsigned bit-ops
(`^`, `u32`, `ushr`, `bitrev`):
  1. `adler32_verified(src)`              — Bit-exact RFC 1950 Adler-32 (`zlib.adler32`).
  2. `deflate_decompress_verified(src, out, mode)`:
       - `mode == 0`: Raw RFC 1951 multi-block `BFINAL` DEFLATE (`BTYPE=00` Stored,
                      `BTYPE=01` Fixed-Huffman, `BTYPE=10` Dynamic-Huffman 1..15-bit canonical
                      trees with 9-bit / 8-bit fast LUTs + 10..15-bit fallback & Kraft check).
       - `mode == 1`: Full RFC 1950 `zlib` (header check + full DEFLATE + Adler-32 verification).
       - `mode == 2`: Full RFC 1952 `gzip` (header/FEXTRA/FNAME/FCOMMENT/FHCRC + full DEFLATE
                      + IEEE CRC-32 & ISIZE verification).
"""

from nytro import (
    LocalArray,
    MutSlice,
    Slice,
    bitrev,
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


@verified
def adler32_verified(src: Slice[u8]) -> i64:
    """Formally verified RFC 1950 Adler-32 checksum (`zlib.adler32` bit-exact)."""
    requires(len(src) >= 1)
    requires(len(src) <= 100000000)
    ensures(result >= 0)

    n: i64 = len(src)
    s1: i64 = 1
    s2: i64 = 0
    for i in range(0, n):
        s1 = (s1 + i64(src[i])) % 65521
        s2 = (s2 + s1) % 65521
    return u32((s2 << 16) | s1)


@verified
def deflate_decompress_verified(src: Slice[u8], out: MutSlice[u8], mode: i64) -> i64:
    """Unified verified RFC 1951 DEFLATE (`mode=0`), RFC 1950 zlib (`mode=1`), & RFC 1952 gzip (`mode=2`).

    Returns decompressed byte count `>= 0` on valid input, or `-1` on any corrupt header,
    over-subscribed Huffman tree, OOB back-reference, output overflow, or checksum mismatch.
    """
    requires(len(src) >= 1)
    requires(len(src) <= 50000000)
    requires(len(out) >= 1)
    requires(len(out) <= 50000000)
    requires(mode >= 0)
    requires(mode <= 2)

    slen: i64 = len(src)
    olen: i64 = len(out)
    start_ip: i64 = 0
    end_ip: i64 = slen

    # --- Container Header Validation (`mode=1` zlib, `mode=2` gzip) ---
    if mode == 1:
        if slen < 6:
            return -1
        cmf: i64 = i64(src[0])
        flg: i64 = i64(src[1])
        if (cmf & 15) != 8:
            return -1
        if ushr(cmf, 4) > 7:
            return -1
        if (flg & 32) != 0:
            return -1
        if (((cmf << 8) | flg) % 31) != 0:
            return -1
        start_ip = 2
        end_ip = slen - 4
    elif mode == 2:
        if slen < 18:
            return -1
        if i64(src[0]) != 31:
            return -1
        if i64(src[1]) != 139:
            return -1
        if i64(src[2]) != 8:
            return -1
        gflg: i64 = i64(src[3])
        end_ip = slen - 8
        hp: i64 = 10
        if (gflg & 4) != 0:
            if hp + 2 > end_ip:
                return -1
            xlen: i64 = (i64(src[hp]) | (i64(src[hp + 1]) << 8)) & 65535
            hp += 2
            if hp + xlen > end_ip:
                return -1
            hp += xlen
            if hp > end_ip:
                return -1
        if (gflg & 8) != 0:
            while hp < end_ip:
                invariant(hp >= 0)
                invariant(hp <= end_ip)
                decreases(end_ip - hp)
                b_fn: i64 = i64(src[hp])
                hp += 1
                if b_fn == 0:
                    break
        if (gflg & 16) != 0:
            while hp < end_ip:
                invariant(hp >= 0)
                invariant(hp <= end_ip)
                decreases(end_ip - hp)
                b_fc: i64 = i64(src[hp])
                hp += 1
                if b_fc == 0:
                    break
        if (gflg & 2) != 0:
            if hp + 2 > end_ip:
                return -1
            hp += 2
        if hp > end_ip:
            return -1
        start_ip = hp

    if start_ip > end_ip:
        return -1

    # --- RFC 1951 Length, Distance & Code-Length Order Tables on Stack ---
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

    cl_order: LocalArray[u8, 19] = local_array(u8, 19)
    cl_order[0] = u8(16)
    cl_order[1] = u8(17)
    cl_order[2] = u8(18)
    cl_order[3] = u8(0)
    cl_order[4] = u8(8)
    cl_order[5] = u8(7)
    cl_order[6] = u8(9)
    cl_order[7] = u8(6)
    cl_order[8] = u8(10)
    cl_order[9] = u8(5)
    cl_order[10] = u8(11)
    cl_order[11] = u8(4)
    cl_order[12] = u8(12)
    cl_order[13] = u8(3)
    cl_order[14] = u8(13)
    cl_order[15] = u8(2)
    cl_order[16] = u8(14)
    cl_order[17] = u8(1)
    cl_order[18] = u8(15)

    # Canonical Huffman scratch tables (~6 KB total stack, zero heap!)
    cl_lens: LocalArray[u8, 19] = local_array(u8, 19)
    cl_lut: LocalArray[i32, 128] = local_array(i32, 128)
    all_lens: LocalArray[u8, 320] = local_array(u8, 320)

    ll_fast: LocalArray[i32, 512] = local_array(i32, 512)
    ll_counts: LocalArray[i32, 16] = local_array(i32, 16)
    ll_first_code: LocalArray[i32, 16] = local_array(i32, 16)
    ll_first_sym: LocalArray[i32, 16] = local_array(i32, 16)
    ll_syms: LocalArray[i32, 320] = local_array(i32, 320)

    d_fast: LocalArray[i32, 256] = local_array(i32, 256)
    d_counts: LocalArray[i32, 16] = local_array(i32, 16)
    d_first_code: LocalArray[i32, 16] = local_array(i32, 16)
    d_first_sym: LocalArray[i32, 16] = local_array(i32, 16)
    d_syms: LocalArray[i32, 32] = local_array(i32, 32)

    bl_next: LocalArray[i32, 16] = local_array(i32, 16)
    bl_offs: LocalArray[i32, 16] = local_array(i32, 16)

    ip: i64 = start_ip
    op: i64 = 0
    bitbuf: i64 = 0
    bitcnt: i64 = 0
    bfinal: i64 = 0

    blk_budget: i64 = end_ip - start_ip + 64
    while bfinal == 0 and blk_budget > 0:
        invariant(blk_budget >= 0)
        invariant(ip >= 0)
        invariant(ip <= end_ip)
        invariant(op >= 0)
        invariant(op <= olen)
        invariant(bitcnt >= 0)
        invariant(bitcnt <= 56)
        decreases(blk_budget)
        blk_budget -= 1

        if bitcnt < 8 and ip < end_ip:
            bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
            bitcnt += 8
            ip += 1
        if bitcnt < 3:
            return -1
        bfinal = bitbuf & 1
        btype: i64 = ushr(bitbuf, 1) & 3
        bitbuf = ushr(bitbuf, 3)
        bitcnt -= 3
        if bitcnt < 0:
            return -1

        if btype == 0:
            # --- BTYPE=00: Stored Uncompressed Block ---
            drop: i64 = bitcnt & 7
            bitbuf = ushr(bitbuf, drop)
            bitcnt -= drop
            if bitcnt < 0:
                return -1
            unread: i64 = bitcnt // 8
            if unread >= 0 and unread <= ip:
                ip -= unread
            bitbuf = 0
            bitcnt = 0
            if ip < 0:
                return -1
            if ip + 4 > end_ip:
                return -1
            blen: i64 = (i64(src[ip]) | (i64(src[ip + 1]) << 8)) & 65535
            nlen: i64 = (i64(src[ip + 2]) | (i64(src[ip + 3]) << 8)) & 65535
            if (blen ^ nlen) != 65535:
                return -1
            ip += 4
            rem_s: i64 = blen
            if ip + rem_s > end_ip:
                return -1
            if op + rem_s > olen:
                return -1
            while rem_s > 0:
                invariant(rem_s >= 0)
                invariant(ip >= 0)
                invariant(ip <= end_ip)
                invariant(op >= 0)
                invariant(op <= olen)
                decreases(rem_s)
                if ip >= end_ip:
                    return -1
                if op >= olen:
                    return -1
                out[op] = src[ip]
                ip += 1
                op += 1
                rem_s -= 1
            continue

        if btype != 1 and btype != 2:
            return -1

        for zi in range(0, 512):
            ll_fast[zi] = i32(0)
        for zi in range(0, 256):
            d_fast[zi] = i32(0)
        for zi in range(0, 16):
            ll_counts[zi] = i32(0)
            ll_first_code[zi] = i32(0)
            ll_first_sym[zi] = i32(0)
            d_counts[zi] = i32(0)
            d_first_code[zi] = i32(0)
            d_first_sym[zi] = i32(0)

        hlit: i64 = 288
        hdist: i64 = 32

        if btype == 1:
            # --- BTYPE=01: Fixed Huffman ---
            for s in range(0, 144):
                all_lens[s] = u8(8)
            for s in range(144, 256):
                all_lens[s] = u8(9)
            for s in range(256, 280):
                all_lens[s] = u8(7)
            for s in range(280, 288):
                all_lens[s] = u8(8)
            for s in range(288, 320):
                all_lens[s] = u8(5)
        else:
            # --- BTYPE=10: Dynamic Huffman ---
            if bitcnt < 16 and ip < end_ip:
                bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                bitcnt += 8
                ip += 1
            if bitcnt < 16 and ip < end_ip:
                bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                bitcnt += 8
                ip += 1
            if bitcnt < 14:
                return -1
            hlit = (bitbuf & 31) + 257
            hdist = (ushr(bitbuf, 5) & 31) + 1
            hclen: i64 = (ushr(bitbuf, 10) & 15) + 4
            bitbuf = ushr(bitbuf, 14)
            bitcnt -= 14
            if bitcnt < 0:
                return -1
            if hlit > 286:
                return -1
            if hdist > 30:
                return -1

            for ci in range(0, 19):
                cl_lens[ci] = u8(0)
            ci_r: i64 = 0
            while ci_r < hclen:
                invariant(ci_r >= 0)
                invariant(ci_r <= hclen)
                invariant(ip >= 0)
                invariant(ip <= end_ip)
                invariant(bitcnt >= 0)
                invariant(bitcnt <= 56)
                decreases(hclen - ci_r)
                if bitcnt < 3 and ip < end_ip:
                    bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                    bitcnt += 8
                    ip += 1
                if bitcnt < 3:
                    return -1
                ord_idx: i64 = i64(cl_order[ci_r]) & 31
                if ord_idx < 19:
                    cl_lens[ord_idx] = u8(bitbuf & 7)
                bitbuf = ushr(bitbuf, 3)
                bitcnt -= 3
                if bitcnt < 0:
                    return -1
                ci_r += 1

            # Build 7-bit canonical LUT for code-length alphabet (0..18)
            for ci in range(0, 128):
                cl_lut[ci] = i32(0)
            for bi in range(0, 16):
                bl_next[bi] = i32(0)
                bl_offs[bi] = i32(0)
            for ci in range(0, 19):
                l_c: i64 = i64(cl_lens[ci]) & 7
                if l_c > 0:
                    bl_offs[l_c] = i32((i64(bl_offs[l_c]) & 31) + 1)
            cl_code: i64 = 0
            for bi in range(1, 8):
                cl_code = ((cl_code + (i64(bl_offs[bi - 1]) & 31)) << 1) & 1023
                bl_next[bi] = i32(cl_code)
            for ci in range(0, 19):
                l_c2: i64 = i64(cl_lens[ci]) & 7
                if l_c2 >= 1 and l_c2 <= 7:
                    c_val: i64 = i64(bl_next[l_c2]) & 127
                    bl_next[l_c2] = i32(c_val + 1)
                    rev_c: i64 = bitrev(c_val, 7)
                    rev_shift: i64 = 7 - l_c2
                    rev_low: i64 = ushr(rev_c, rev_shift) & 127
                    step_c: i64 = 1 << l_c2
                    packed_c: i32 = i32((l_c2 << 8) | ci)
                    fill_i: i64 = rev_low
                    while fill_i < 128:
                        invariant(fill_i >= 0)
                        invariant(step_c >= 2)
                        decreases(128 - fill_i)
                        cl_lut[fill_i] = packed_c
                        fill_i += step_c

            total_syms: i64 = hlit + hdist
            si: i64 = 0
            cl_budget: i64 = 320
            for zi in range(0, 320):
                all_lens[zi] = u8(0)
            while si < total_syms and cl_budget > 0:
                invariant(cl_budget >= 0)
                invariant(si >= 0)
                invariant(si <= total_syms)
                invariant(ip >= 0)
                invariant(ip <= end_ip)
                invariant(bitcnt >= 0)
                invariant(bitcnt <= 56)
                decreases(cl_budget)
                cl_budget -= 1

                if bitcnt < 16 and ip < end_ip:
                    bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                    bitcnt += 8
                    ip += 1
                if bitcnt < 16 and ip < end_ip:
                    bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                    bitcnt += 8
                    ip += 1
                ce: i64 = i64(cl_lut[bitbuf & 127])
                cnb: i64 = ushr(ce, 8) & 15
                csym: i64 = ce & 255
                if cnb == 0:
                    return -1
                if bitcnt < cnb:
                    return -1
                bitbuf = ushr(bitbuf, cnb)
                bitcnt -= cnb
                if bitcnt < 0:
                    return -1

                if csym < 16:
                    if si >= 320:
                        return -1
                    all_lens[si] = u8(csym)
                    si += 1
                elif csym == 16:
                    if si <= 0:
                        return -1
                    if bitcnt < 2:
                        return -1
                    rep16: i64 = (bitbuf & 3) + 3
                    bitbuf = ushr(bitbuf, 2)
                    bitcnt -= 2
                    if bitcnt < 0:
                        return -1
                    pidx: i64 = si - 1
                    if pidx < 0:
                        return -1
                    if pidx >= 320:
                        return -1
                    prev_l: u8 = all_lens[pidx]
                    if si + rep16 > total_syms:
                        return -1
                    # Unrolled 1st iteration guarantees strict progress `si >= si_0 + 1`!
                    if si >= 320:
                        return -1
                    all_lens[si] = prev_l
                    si += 1
                    rep16 -= 1
                    while rep16 > 0:
                        invariant(rep16 >= 0)
                        invariant(si >= 1)
                        invariant(si <= total_syms)
                        decreases(rep16)
                        if si >= 320:
                            return -1
                        if si >= total_syms:
                            return -1
                        all_lens[si] = prev_l
                        si += 1
                        rep16 -= 1
                elif csym == 17:
                    if bitcnt < 3:
                        return -1
                    rep17: i64 = (bitbuf & 7) + 3
                    bitbuf = ushr(bitbuf, 3)
                    bitcnt -= 3
                    if bitcnt < 0:
                        return -1
                    if si + rep17 > total_syms:
                        return -1
                    si += rep17
                elif csym == 18:
                    if bitcnt < 7:
                        return -1
                    rep18: i64 = (bitbuf & 127) + 11
                    bitbuf = ushr(bitbuf, 7)
                    bitcnt -= 7
                    if bitcnt < 0:
                        return -1
                    if si + rep18 > total_syms:
                        return -1
                    si += rep18
                else:
                    return -1

            if i64(all_lens[256]) == 0:
                return -1

        # Build canonical Lit/Len tree (9-bit fast LUT + 10..15-bit fallback + Kraft check)
        for s in range(0, hlit):
            l_ll: i64 = i64(all_lens[s]) & 15
            if l_ll > 0:
                ll_counts[l_ll] = i32((i64(ll_counts[l_ll]) & 511) + 1)

        ll_left: i64 = 1
        ll_code: i64 = 0
        ll_off: i64 = 0
        for bi in range(1, 16):
            cnt_b: i64 = i64(ll_counts[bi]) & 511
            ll_left = (ll_left << 1) - cnt_b
            if ll_left < 0:
                return -1
            # At most 1 << 15 after 15 doublings, which the verifier cannot count.
            ll_left = min(ll_left, 32768)
            ll_code = ((ll_code + (i64(ll_counts[bi - 1]) & 511)) << 1) & 65535
            ll_first_code[bi] = i32(ll_code)
            bl_next[bi] = i32(ll_code)
            ll_first_sym[bi] = i32(ll_off)
            bl_offs[bi] = i32(ll_off)
            ll_off += cnt_b
            if ll_off > 320:
                return -1

        for s in range(0, hlit):
            l_ll2: i64 = i64(all_lens[s]) & 15
            if l_ll2 >= 1 and l_ll2 <= 15:
                pos_s: i64 = i64(bl_offs[l_ll2]) & 511
                if pos_s < 320:
                    ll_syms[pos_s] = i32(s)
                    bl_offs[l_ll2] = i32(pos_s + 1)
                c_ll: i64 = i64(bl_next[l_ll2]) & 65535
                bl_next[l_ll2] = i32(c_ll + 1)
                if l_ll2 <= 9:
                    rev_ll: i64 = ushr(bitrev(c_ll & 511, 9), 9 - l_ll2) & 511
                    step_ll: i64 = 1 << l_ll2
                    pack_ll: i32 = i32((l_ll2 << 12) | s)
                    fi: i64 = rev_ll
                    while fi < 512:
                        invariant(fi >= 0)
                        invariant(step_ll >= 2)
                        decreases(512 - fi)
                        ll_fast[fi] = pack_ll
                        fi += step_ll

        # Build canonical Distance tree (8-bit fast LUT + 9..15-bit fallback + Kraft check)
        for s in range(0, hdist):
            d_lidx: i64 = hlit + s
            if d_lidx < 320:
                l_d: i64 = i64(all_lens[d_lidx]) & 15
                if l_d > 0:
                    d_counts[l_d] = i32((i64(d_counts[l_d]) & 63) + 1)

        d_left: i64 = 1
        d_code: i64 = 0
        d_off: i64 = 0
        for bi in range(1, 16):
            cnt_d: i64 = i64(d_counts[bi]) & 63
            d_left = (d_left << 1) - cnt_d
            if d_left < 0:
                return -1
            # At most 1 << 15 after 15 doublings, which the verifier cannot count.
            d_left = min(d_left, 32768)
            d_code = ((d_code + (i64(d_counts[bi - 1]) & 63)) << 1) & 65535
            d_first_code[bi] = i32(d_code)
            bl_next[bi] = i32(d_code)
            d_first_sym[bi] = i32(d_off)
            bl_offs[bi] = i32(d_off)
            d_off += cnt_d
            if d_off > 32:
                return -1

        for s in range(0, hdist):
            d_lidx2: i64 = hlit + s
            if d_lidx2 < 320:
                l_d2: i64 = i64(all_lens[d_lidx2]) & 15
                if l_d2 >= 1 and l_d2 <= 15:
                    pos_d: i64 = i64(bl_offs[l_d2]) & 31
                    d_syms[pos_d] = i32(s)
                    bl_offs[l_d2] = i32(pos_d + 1)
                    c_d: i64 = i64(bl_next[l_d2]) & 65535
                    bl_next[l_d2] = i32(c_d + 1)
                    if l_d2 <= 8:
                        rev_d: i64 = ushr(bitrev(c_d & 255, 8), 8 - l_d2) & 255
                        step_d: i64 = 1 << l_d2
                        pack_d: i32 = i32((l_d2 << 8) | s)
                        fd: i64 = rev_d
                        while fd < 256:
                            invariant(fd >= 0)
                            invariant(step_d >= 2)
                            decreases(256 - fd)
                            d_fast[fd] = pack_d
                            fd += step_d

        # --- Huffman Symbol Decode Loop ---
        sym_budget: i64 = olen - op + 1
        eob_hit: i64 = 0
        while sym_budget > 0:
            invariant(sym_budget >= 0)
            invariant(ip >= 0)
            invariant(ip <= end_ip)
            invariant(op >= 0)
            invariant(op <= olen)
            invariant(bitcnt >= 0)
            invariant(bitcnt <= 56)
            decreases(sym_budget)
            sym_budget -= 1

            if bitcnt < 24 and ip < end_ip:
                bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                bitcnt += 8
                ip += 1
            if bitcnt < 24 and ip < end_ip:
                bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                bitcnt += 8
                ip += 1
            if bitcnt < 24 and ip < end_ip:
                bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                bitcnt += 8
                ip += 1

            ll_e: i64 = i64(ll_fast[bitbuf & 511])
            nb: i64 = ushr(ll_e, 12) & 15
            sym: i64 = ll_e & 4095
            if nb == 0:
                code_hi: i64 = bitrev(bitbuf & 511, 9)
                found_ll: i64 = 0
                for bl in range(10, 16):
                    code_hi = ((code_hi << 1) | (ushr(bitbuf, bl - 1) & 1)) & 65535
                    fc: i64 = i64(ll_first_code[bl]) & 65535
                    cnt_l: i64 = i64(ll_counts[bl]) & 511
                    if code_hi >= fc and code_hi - fc < cnt_l:
                        sidx: i64 = (i64(ll_first_sym[bl]) & 511) + (code_hi - fc)
                        if sidx < 320:
                            sym = i64(ll_syms[sidx]) & 511
                            nb = bl
                            found_ll = 1
                        break
                if found_ll == 0:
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
                eob_hit = 1
                break
            else:
                if sym > 285:
                    return -1
                lidx: i64 = sym - 257
                mlen: i64 = i64(len_base[lidx & 31]) & 511
                lex: i64 = i64(len_extra[lidx & 31]) & 7
                if lex > 0:
                    if bitcnt < lex and ip < end_ip:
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

                if bitcnt < 24 and ip < end_ip:
                    bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                    bitcnt += 8
                    ip += 1
                if bitcnt < 24 and ip < end_ip:
                    bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                    bitcnt += 8
                    ip += 1
                if bitcnt < 24 and ip < end_ip:
                    bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                    bitcnt += 8
                    ip += 1

                de: i64 = i64(d_fast[bitbuf & 255])
                dnb: i64 = ushr(de, 8) & 15
                dcode: i64 = de & 255
                if dnb == 0:
                    dcode_hi: i64 = bitrev(bitbuf & 255, 8)
                    found_d: i64 = 0
                    for bl in range(9, 16):
                        dcode_hi = ((dcode_hi << 1) | (ushr(bitbuf, bl - 1) & 1)) & 65535
                        dfc: i64 = i64(d_first_code[bl]) & 65535
                        dcnt: i64 = i64(d_counts[bl]) & 63
                        if dcode_hi >= dfc and dcode_hi - dfc < dcnt:
                            didx: i64 = (i64(d_first_sym[bl]) & 31) + (dcode_hi - dfc)
                            if didx < 32:
                                dcode = i64(d_syms[didx]) & 31
                                dnb = bl
                                found_d = 1
                            break
                    if found_d == 0:
                        return -1

                if bitcnt < dnb:
                    return -1
                bitbuf = ushr(bitbuf, dnb)
                bitcnt -= dnb
                if bitcnt < 0:
                    return -1
                if dcode >= 30:
                    return -1

                dist: i64 = i64(dist_base[dcode & 31]) & 65535
                dex: i64 = i64(dist_extra[dcode & 31]) & 15
                if dex > 0:
                    if bitcnt < dex and ip < end_ip:
                        bitbuf = bitbuf | (i64(src[ip]) << bitcnt)
                        bitcnt += 8
                        ip += 1
                    if bitcnt < dex and ip < end_ip:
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

        if eob_hit == 0:
            return -1

    if bfinal == 0:
        return -1

    # --- Container Trailer Integrity Verification ---
    if mode == 1:
        if end_ip + 4 > slen:
            return -1
        exp_adler: i64 = u32(
            (i64(src[end_ip]) << 24)
            | (i64(src[end_ip + 1]) << 16)
            | (i64(src[end_ip + 2]) << 8)
            | i64(src[end_ip + 3])
        )
        as1: i64 = 1
        as2: i64 = 0
        for apos in range(0, op):
            as1 = (as1 + i64(out[apos])) % 65521
            as2 = (as2 + as1) % 65521
        if u32((as2 << 16) | as1) != exp_adler:
            return -1
    elif mode == 2:
        if end_ip + 8 > slen:
            return -1
        exp_crc: i64 = u32(
            i64(src[end_ip])
            | (i64(src[end_ip + 1]) << 8)
            | (i64(src[end_ip + 2]) << 16)
            | (i64(src[end_ip + 3]) << 24)
        )
        exp_isize: i64 = u32(
            i64(src[end_ip + 4])
            | (i64(src[end_ip + 5]) << 8)
            | (i64(src[end_ip + 6]) << 16)
            | (i64(src[end_ip + 7]) << 24)
        )
        if u32(op) != exp_isize:
            return -1
        ctbl: LocalArray[i64, 256] = local_array(i64, 256)
        for ti in range(0, 256):
            cc: i64 = ti
            for _ in range(0, 8):
                if (cc & 1) != 0:
                    cc = ushr(cc, 1) ^ 3988292384
                else:
                    cc = ushr(cc, 1)
            ctbl[ti] = u32(cc)
        crc: i64 = 4294967295
        for ci2 in range(0, op):
            cidx: i64 = (crc ^ i64(out[ci2])) & 255
            crc = u32(ushr(crc, 8) ^ ctbl[cidx])
        if u32(crc ^ 4294967295) != exp_crc:
            return -1

    return op
