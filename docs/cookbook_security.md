# Backend & Security Codecs Cookbook

**Who this guide is for:** Backend systems engineers, security architects, parser/codec authors, and cryptographic/supply-chain teams.

**What PyRattle solves for you:**
- Parsing untrusted bytes (DEFLATE/zlib/gzip, LZ4, JSON, Protobuf, UTF-8) in C/C++ is the #1 source of buffer-overflow CVEs, heap corruption, and zip-bomb DoS loops — while pure Python is `50×–200×` too slow.
- PyRattle lets you write parsers and crypto primitives in everyday Python with stack-allocated `LocalArray[T, N]`, unsigned bit-ops (`^`, `u32`, `ushr`, `popcount`, `ctz`, `bitrev`), `while + decreases(...)` termination proofs, and **`RULE CONSTANT_TIME`** (proving zero secret-dependent branches or memory accesses).

---

## Live-Measured Security & Codec Performance (Apple M3 Pro)

| Security / Codec Workload | Pure Python | CPython C / Unverified C | **PyRattle `v3.0.0` (Verified C11)** | Mathematically Proved (Frozen `PyVIR`) |
|---|---:|---:|---:|---|
| **Full Dynamic-Huffman DEFLATE / `zlib` / `gzip`** (`examples/verified_deflate_full.py`) | ~`1–2 MiB/s` | C `zlib` (CVE history) | **`177.6 MiB/s`** (bit-exact vs `zlib` L0/L1/L6/L9 + `gzip`) | **393 obligations, 380/380 Z3 `unsat` (28 ms)**, zero heap allocs, `WHILE_TERM` zip-bomb proof |
| **LZ4 Block Decompression** (`examples/verified_while_demos.py`) | Slow | C `lz4` (unproved) | **`18–26 GB/s`** | `WHILE_TERM` + `BOUNDS_INT` (zero OOB back-ref copy) |
| **UTF-8 Validation** (`pyrattle.stdlib.codecs.validate_utf8`) | Slow | CPython C | **`2.96 GB/s`** | `BOUNDS_INT`, zero overlong/surrogate OOB reads |
| **IEEE CRC-32** (`pyrattle.stdlib.codecs.crc32`) | Slow | `zlib.crc32` | **Stack-LUT C11 (`LocalArray[i64, 256]`)** | `BOUNDS_INT`, `OVERFLOW_INT`, unsigned `u32`/`ushr` |
| **Constant-Time Crypto (`ChaCha20` / `SHA-256` / HMAC)** | Timing-leaky | OpenSSL (large TCB) | **Verified C11 (`RULE CONSTANT_TIME`)** | **Zero secret-dependent branches or secret-indexed loads** |
| **Standalone TCB & Supply-Chain Audit (`pyrattle-check`)** | None | None | **`384 KiB` standalone binary (`~130 µs` cert)** | Zero external Rust crates; 1-bit flip in `.abi3.so`/`.pyvir` rejected |

---

## 1. Zero-Proof Level-1 Codecs (`pyrattle.stdlib.codecs`)

```python
import numpy as np
from pyrattle.stdlib import codecs

buf = np.frombuffer(b'{"order": 42, "ok": true}', dtype=np.uint8)
crc = codecs.crc32(buf)
valid_utf8, codepoints = codecs.validate_utf8(buf)
```

---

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

compressed = zlib.compress(b"hello verified world " * 500, level=6)
out = np.zeros(1_000_000, dtype=np.uint8)
# mode: 0 = raw DEFLATE, 1 = RFC 1950 zlib (+Adler-32), 2 = RFC 1952 gzip (+CRC-32 + ISIZE)
n = vdef.deflate_decompress_verified(np.frombuffer(compressed, dtype=np.uint8), out, 1)
# Returns exact byte count >= 0, or -1 on any corrupt header, bad Huffman tree, zip-bomb, or checksum mismatch!
```

---

## 3. Zero-Heap Stack-LUT Parser (`LocalArray[T, N]`)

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

---

## 4. Constant-Time Cryptography (`RULE CONSTANT_TIME`) & Independent TCB Auditing

Mark secret keys/tags with `secret(...)` and PyRattle rejects any secret-dependent branch (`if secret_byte == ...`) or secret-indexed lookup (`table[secret_byte]`) at compile time (see `examples/verified_crypto_ct.py` and `benchmarks/test_v56_constant_time_crypto.py`).

Security teams can pin and verify production binaries independently using the standalone `384 KiB` `pyrattle-check` artifact (zero Python, zero external Rust crates):

```bash
# Audit bundle integrity & generate Markdown/JSON security dossier
pyrattle bundle build/verified_deflate_full
pyrattle-check --bundle build/verified_deflate_full.bundle.json
pyrattle audit-report build/verified_deflate_full --smt --format json --out security_dossier.json
```
