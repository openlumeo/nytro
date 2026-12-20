"""Flagship PyRattle v1.1.0 Expressiveness Demos:
Multi-Value `Tuple[...]` Returns + Tier-1 Z3 SMT Escalation (`RULE BOUNDS_SMT`).

1. `decode_varint_tuple`  — Streaming LEB128 varint decoder returning `(value, next_pos)`
2. `validate_utf8_stream` — RFC 3629 UTF-8 byte-stream validator returning `(codepoints, err_offset)`
3. `ring_buffer_sum_smt`  — Modulo circular ring buffer `(head + k) % cap` proved via Tier-1 Z3 SMT
4. `strided_tile_sum_smt` — Nonlinear `r * stride + c` access (no `shape_2d`) proved via Tier-1 Z3 SMT
"""

from pyrattle import (
    Slice,
    Tuple,
    all_in,
    decreases,
    f64,
    i64,
    invariant,
    requires,
    u8,
    verified,
)


@verified(target="c")
def decode_varint_tuple(src: Slice[u8], start: i64) -> Tuple[i64, i64]:
    """Decode one unsigned LEB128 varint starting at `start`.
    Returns `(value, next_pos)` on success, or `(-1, start)` on truncated/overflowing input.
    """
    requires(len(src) >= 1)
    requires(len(src) <= 67108864)
    requires(start >= 0)
    requires(start <= len(src))

    n: i64 = len(src)
    pos: i64 = start
    acc: i64 = 0
    shift: i64 = 0
    while pos < n:
        invariant(pos >= start)
        invariant(pos <= n)
        invariant(shift >= 0)
        invariant(shift <= 63)
        invariant(acc >= 0)
        decreases(n - pos)
        b: i64 = i64(src[pos])
        pos += 1
        lo7: i64 = b & 127
        if shift >= 56:
            return (-1, start)
        acc = acc | (lo7 << shift)
        if b < 128:
            return (acc, pos)
        shift += 7
    return (-1, start)


@verified(target="c")
def validate_utf8_stream(data: Slice[u8]) -> Tuple[i64, i64]:
    """RFC 3629 UTF-8 validator with overlong, surrogate, and >U+10FFFF rejection.
    Returns `(codepoint_count, -1)` if valid, or `(codepoints_before_err, error_offset)` if invalid.
    """
    requires(len(data) >= 1)
    requires(len(data) <= 67108864)

    n: i64 = len(data)
    ip: i64 = 0
    cp: i64 = 0
    while ip < n:
        invariant(ip >= 0)
        invariant(ip <= n)
        invariant(cp >= 0)
        invariant(cp <= ip)
        decreases(n - ip)
        b0: i64 = i64(data[ip])
        if b0 < 128:
            ip += 1
            cp += 1
        elif b0 >= 194 and b0 <= 223:
            if ip + 2 > n:
                return (cp, ip)
            b1: i64 = i64(data[ip + 1])
            if (b1 & 192) != 128:
                return (cp, ip)
            ip += 2
            cp += 1
        elif b0 >= 224 and b0 <= 239:
            if ip + 3 > n:
                return (cp, ip)
            b1: i64 = i64(data[ip + 1])
            b2: i64 = i64(data[ip + 2])
            if (b1 & 192) != 128 or (b2 & 192) != 128:
                return (cp, ip)
            if b0 == 224 and b1 < 160:
                return (cp, ip)
            if b0 == 237 and b1 >= 160:
                return (cp, ip)
            ip += 3
            cp += 1
        elif b0 >= 240 and b0 <= 244:
            if ip + 4 > n:
                return (cp, ip)
            b1: i64 = i64(data[ip + 1])
            b2: i64 = i64(data[ip + 2])
            b3: i64 = i64(data[ip + 3])
            if (b1 & 192) != 128 or (b2 & 192) != 128 or (b3 & 192) != 128:
                return (cp, ip)
            if b0 == 240 and b1 < 144:
                return (cp, ip)
            if b0 == 244 and b1 >= 144:
                return (cp, ip)
            ip += 4
            cp += 1
        else:
            return (cp, ip)
    return (cp, -1)


@verified(target="c")
def ring_buffer_sum_smt(ring: Slice[i64], head: i64, count: i64) -> Tuple[i64, i64]:
    """Sum `count` elements from a circular ring buffer starting at `head`, wrapping modulo `len(ring)`.
    Bounds `0 <= (head + k) % cap < len(ring)` are automatically discharged by Tier-1 Z3 SMT (`RULE BOUNDS_SMT`).
    Returns `(total_sum, next_head)`.
    """
    requires(len(ring) >= 1)
    requires(len(ring) <= 1048576)
    requires(head >= 0)
    requires(head < len(ring))
    requires(count >= 0)
    requires(count <= len(ring))
    requires(all_in(ring, -1000000, 1000000))

    cap: i64 = len(ring)
    total: i64 = 0
    for k in range(0, count):
        slot: i64 = (head + k) % cap
        total += ring[slot]
    next_head: i64 = (head + count) % cap
    return (total, next_head)


@verified(target="c")
def strided_tile_sum_smt(buf: Slice[f64], n_rows: i64, stride: i64) -> f64:
    """Nonlinear strided 1D buffer access `buf[r * stride + c]` without `shape_2d`,
    automatically discharged by Tier-1 Z3 SMT Escalation (`RULE BOUNDS_SMT`).
    """
    requires(n_rows >= 1)
    requires(n_rows <= 4096)
    requires(stride >= 1)
    requires(stride <= 4096)
    requires(len(buf) == n_rows * stride)

    acc: f64 = 0.0
    for r in range(0, n_rows):
        for c in range(0, stride):
            idx: i64 = r * stride + c
            acc += buf[idx]
    return acc
