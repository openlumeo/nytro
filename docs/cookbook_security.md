# Backend & Security Codecs Cookbook

Eliminate buffer-overflow CVEs, heap corruption, and zip-bomb infinite loops in Python parsing paths using stack-allocated `LocalArray[T, N]`, unsigned bit-ops (`^`, `u32`, `ushr`, `popcount`, `ctz`, `bitrev`), and `while` + `decreases(...)` termination proofs.

## 1. Zero-Proof Level-1 Codecs (`pyrattle.stdlib.codecs`)

```python
import numpy as np
from pyrattle.stdlib import codecs

buf = np.frombuffer(b'{"order": 42, "ok": true}', dtype=np.uint8)
crc = codecs.crc32(buf)
valid_utf8, codepoints = codecs.validate_utf8(buf)
```

## 2. Full Formally Verified RFC 1951 Dynamic-Huffman DEFLATE, `zlib` & `gzip`

`examples/verified_deflate_full.py` proves **393 obligations** (**380/380 live Z3 `unsat` in `28 ms`**) with **zero heap allocations** and bit-exact parity against CPython `zlib` (L0/L1/L6/L9, Stored + Fixed + Dynamic-Huffman multi-block) and `gzip` (`177.6 MiB/s` on Apple M3 Pro):

```bash
pyrattle build examples/verified_deflate_full.py --out-dir build
pyrattle-check build/verified_deflate_full.pyrcert \
  --pyvir build/verified_deflate_full.pyvir \
  --smt build/verified_deflate_full.smt2 \
  --require-external
```

```python
import zlib, numpy as np
import build.verified_deflate_full as vdef

compressed = zlib.compress(open("PRD.md", "rb").read(), level=6)
out = np.zeros(1_000_000, dtype=np.uint8)
# mode: 0 = raw DEFLATE, 1 = RFC 1950 zlib (+Adler-32), 2 = RFC 1952 gzip (+CRC-32 + ISIZE)
n = vdef.deflate_decompress_verified(np.frombuffer(compressed, dtype=np.uint8), out, 1)
# Returns exact byte count >= 0, or -1 on any corrupt header, bad Huffman tree, zip-bomb, or checksum mismatch!
```

## 3. Writing a Zero-Heap Stack-LUT Parser with `LocalArray[T, N]`

```python
from pyrattle import Slice, LocalArray, local_array, i64, u8, u32, ushr, requires, ensures, verified

@verified
def crc32_ieee(src: Slice[u8]) -> i64:
    requires(len(src) >= 1 and len(src) <= 100000000)
    ensures(result >= 0)
    tbl: LocalArray[i64, 256] = local_array(i64, 256)
    for i in range(0, 256):
        c: i64 = i
        for _ in range(0, 8):
            c = (ushr(c, 1) ^ 3988292384) if (c & 1) != 0 else ushr(c, 1)
        tbl[i] = u32(c)
    crc: i64 = 4294967295
    for i in range(0, len(src)):
        crc = u32(ushr(crc, 8) ^ tbl[(crc ^ i64(src[i])) & 255])
    return u32(crc ^ 4294967295)
```
