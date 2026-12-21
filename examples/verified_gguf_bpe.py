"""Formally Verified GGUF Model-File Parser, BPE Merge Loop & UTF-8 SSE Delta Guard (`v2.3.0` — Phase 3A).

Hardens the untrusted model-file and tokenizer perimeter in `pyrattle-serve`:
  1. `parse_gguf_header_verified`: Validates GGUF v2/v3 magic, version, tensor_count & kv_count
     with zero OOB reads and zero `i64` overflow (`Tuple[i64, i64, i64]`).
  2. `validate_gguf_tensor_table`: Proves every tensor `[data_start + off, data_start + off + size)`
     fits inside `file_len` with zero `i64` overflow (blocks hostile malformed GGUF files).
  3. `bpe_merge_step_verified`:    Bounded `while` + `decreases(...)` BPE pair-merge pass.
  4. `utf8_safe_sse_prefix`:       Returns longest complete UTF-8 prefix byte count so SSE deltas
                                   never emit torn multi-byte UTF-8 sequences.
"""

from pyrattle import (
    MutSlice,
    Slice,
    Tuple,
    decreases,
    ensures,
    i32,
    i64,
    invariant,
    requires,
    u8,
    verified,
)


@verified
def parse_gguf_header_verified(src: Slice[u8]) -> Tuple[i64, i64, i64]:
    """Parse and validate a 24-byte GGUF v2/v3 binary header -> `(version, n_tensors, n_kv)` or `(-1, 0, 0)`."""
    requires(len(src) >= 1)
    requires(len(src) <= 100000000)

    if len(src) < 24:
        return -1, 0, 0

    # Magic bytes: 'G' 'G' 'U' 'F' (71, 71, 85, 70)
    if i64(src[0]) != 71:
        return -1, 0, 0
    if i64(src[1]) != 71:
        return -1, 0, 0
    if i64(src[2]) != 85:
        return -1, 0, 0
    if i64(src[3]) != 70:
        return -1, 0, 0

    ver: i64 = (
        i64(src[4])
        | (i64(src[5]) << 8)
        | (i64(src[6]) << 16)
        | (i64(src[7]) << 24)
    )
    if ver != 2 and ver != 3:
        return -1, 0, 0

    # Reject absurdly large upper 32 bits in tensor_count / kv_count (DoS & overflow guard)
    if i64(src[12]) != 0 or i64(src[13]) != 0 or i64(src[14]) != 0 or i64(src[15]) != 0:
        return -1, 0, 0
    if i64(src[20]) != 0 or i64(src[21]) != 0 or i64(src[22]) != 0 or i64(src[23]) != 0:
        return -1, 0, 0

    n_tensors: i64 = (
        i64(src[8])
        | (i64(src[9]) << 8)
        | (i64(src[10]) << 16)
        | (i64(src[11]) << 24)
    )
    n_kv: i64 = (
        i64(src[16])
        | (i64(src[17]) << 8)
        | (i64(src[18]) << 16)
        | (i64(src[19]) << 24)
    )
    if n_tensors > 1000000 or n_kv > 1000000:
        return -1, 0, 0
    return ver, n_tensors, n_kv


@verified
def validate_gguf_tensor_table(
    offsets: Slice[i64],
    nbytes: Slice[i64],
    data_start: i64,
    file_len: i64,
) -> i64:
    """Validate every tensor `[data_start + offsets[i], +nbytes[i])` fits in `file_len` with 0 overflow."""
    requires(len(offsets) >= 1)
    requires(len(offsets) <= 1000000)
    requires(len(nbytes) == len(offsets))
    requires(data_start >= 24)
    requires(data_start <= file_len)
    requires(file_len <= 1000000000000)
    ensures(result >= 0)

    n: i64 = len(offsets)
    for i in range(0, n):
        off: i64 = offsets[i]
        sz: i64 = nbytes[i]
        if off < 0:
            return 0
        if sz < 0:
            return 0
        if off > file_len - data_start:
            return 0
        rem: i64 = file_len - data_start - off
        if sz > rem:
            return 0
    return 1


@verified
def bpe_merge_step_verified(
    tokens: MutSlice[i32],
    tok_len: i64,
    merge_a: i32,
    merge_b: i32,
    merged_id: i32,
) -> i64:
    """Bounded `while` + `decreases(...)` BPE pair-merge pass over `tokens[0..tok_len)`."""
    requires(len(tokens) >= 1)
    requires(len(tokens) <= 1000000)
    requires(tok_len >= 0)
    requires(tok_len <= len(tokens))
    ensures(result >= 0)

    r: i64 = 0
    w: i64 = 0
    while r < tok_len:
        invariant(r >= 0)
        invariant(r <= tok_len)
        invariant(w >= 0)
        invariant(w <= r)
        decreases(tok_len - r)

        if r + 1 < tok_len:
            if tokens[r] == merge_a and tokens[r + 1] == merge_b:
                tokens[w] = merged_id
                w += 1
                r += 2
                continue
        tokens[w] = tokens[r]
        w += 1
        r += 1
    return w


@verified
def utf8_safe_sse_prefix(buf: Slice[u8]) -> i64:
    """Return longest byte prefix of `buf` ending on a complete UTF-8 codepoint boundary."""
    requires(len(buf) >= 1)
    requires(len(buf) <= 1000000)
    ensures(result >= 0)

    n: i64 = len(buf)
    # Inspect up to the last 4 bytes for a lead byte (max UTF-8 codepoint width = 4)
    check_start: i64 = n - 4
    if check_start < 0:
        check_start = 0

    pos: i64 = n - 1
    while pos >= check_start:
        invariant(pos >= -1)
        invariant(pos < n)
        decreases(pos + 1)

        b: i64 = i64(buf[pos])
        # ASCII (0xxxxxxx) -> buffer ends cleanly on a complete codepoint
        if b < 128:
            return n
        # Continuation byte (10xxxxxx) -> step back to find lead byte
        if b < 192:
            pos -= 1
            continue
        # Multi-byte lead byte: determine required byte width
        need: i64 = 2
        if b >= 240:
            need = 4
        elif b >= 224:
            need = 3
        have: i64 = n - pos
        if have >= need:
            return n
        return pos

    return check_start
