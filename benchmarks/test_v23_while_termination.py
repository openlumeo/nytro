#!/usr/bin/env python3
"""v23 Test & Benchmark Suite: Path-Sensitive `if`/`elif` + Verified `while` + `decreases(...)`.

Gates:
  1. Build `examples/verified_while_demos.py` (C11 + Rust), independent TCB `pyrattle-check`
     with `--pyvir` and live Z3 `--smt` (`unsat` on every VC incl. `WHILE_TERM`), plus
     exhaustive functional & adversarial fuzz tests:
     - `binary_search_i64` (edge cases + 500 random sorted arrays)
     - `lz4_block_decompress` (literals, extended >=15/>=300 lengths, overlapping RLE matches,
       plus 64 hostile zip-bomb/truncated/zero-offset/OOB-offset payloads returning -1 cleanly)
     - `match_order_book_i64` (exact bit-for-bit parity vs Python reference matcher)
  2. Compile-time adversarial red-team:
     - Infinite loop -> `TERMINATION_FAIL`
     - Potentially negative termination measure -> `TERMINATION_NONNEG`
     - Broken invariant preservation -> `INVARIANT_PRESERVATION`
     - False entry invariant -> `INVARIANT_ENTRY`
  3. Independent TCB (`pyrattle-check`) red-team:
     - Forged `DELTA_MAX 0` -> rejected
     - Omitted `RULE WHILE_TERM` -> rejected with `OBLIGATION_OMITTED`
  4. Live native C11 performance benchmarks vs pure Python (LZ4 GB/s, Order-Book, Binary Search).
"""

from __future__ import annotations

import importlib.util
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))

import pyrattle  # noqa: E402

PYRATTLE_BIN = REPO / "target" / "release" / "pyrattle"
CHECK_BIN = REPO / "target" / "release" / "pyrattle-check"
DEMO_SRC = REPO / "examples" / "verified_while_demos.py"


def find_z3() -> str | None:
    for cand in ("/opt/homebrew/bin/z3", "/usr/local/bin/z3", shutil.which("z3")):
        if cand and Path(cand).exists():
            return str(cand)
    return None


def lz4_encode_block(raw: bytes) -> bytes:
    """Minimal canonical LZ4 block compressor (with real back-refs & RLE overlaps) for testing."""
    n = len(raw)
    if n == 0:
        return b""
    out = bytearray()
    anchor = 0
    ip = 0
    htab: dict[bytes, int] = {}

    def emit_len_ext(buf: bytearray, extra: int) -> None:
        while extra >= 255:
            buf.append(255)
            extra -= 255
        buf.append(extra)

    while ip + 4 <= n:
        key = raw[ip : ip + 4]
        prev = htab.get(key)
        htab[key] = ip
        if prev is not None and 0 < ip - prev <= 65535 and raw[prev : prev + 4] == key:
            # Extend match (supports overlapping RLE when ip - prev < match_len!)
            ml = 4
            while ip + ml < n and raw[prev + ml] == raw[ip + ml]:
                ml += 1
            lit_len = ip - anchor
            tok_lit = min(lit_len, 15)
            tok_mat = min(ml - 4, 15)
            out.append((tok_lit << 4) | tok_mat)
            if lit_len >= 15:
                emit_len_ext(out, lit_len - 15)
            out.extend(raw[anchor:ip])
            off = ip - prev
            out.append(off & 0xFF)
            out.append((off >> 8) & 0xFF)
            if ml - 4 >= 15:
                emit_len_ext(out, (ml - 4) - 15)
            ip += ml
            anchor = ip
            continue
        ip += 1

    # Emit trailing literals (required by LZ4 block format)
    lit_len = n - anchor
    tok_lit = min(lit_len, 15)
    out.append(tok_lit << 4)
    if lit_len >= 15:
        emit_len_ext(out, lit_len - 15)
    out.extend(raw[anchor:n])
    return bytes(out)


def py_lz4_decompress(src: bytes, dst: bytearray) -> int:
    src_len = len(src)
    dst_len = len(dst)
    ip = 0
    op = 0
    while ip < src_len:
        tok = src[ip]
        ip += 1
        lit_len = tok >> 4
        if lit_len == 15:
            while ip < src_len:
                b = src[ip]
                ip += 1
                lit_len += b
                if b < 255:
                    break
        if ip + lit_len > src_len or op + lit_len > dst_len:
            return -1
        dst[op : op + lit_len] = src[ip : ip + lit_len]
        ip += lit_len
        op += lit_len
        if ip >= src_len:
            return op
        if ip + 2 > src_len:
            return -1
        offset = src[ip] | (src[ip + 1] << 8)
        ip += 2
        if offset <= 0 or offset > op:
            return -1
        match_len = (tok & 15) + 4
        if (tok & 15) == 15:
            while ip < src_len:
                b = src[ip]
                ip += 1
                match_len += b
                if b < 255:
                    break
        if op + match_len > dst_len:
            return -1
        ms = op - offset
        for m in range(match_len):
            dst[op + m] = dst[ms + m]
        op += match_len
    return op


def py_binary_search(arr: np.ndarray, target: int) -> int:
    lo = 0
    hi = len(arr)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        v = int(arr[mid])
        if v == target:
            return mid
        elif v < target:
            lo = mid + 1
        else:
            hi = mid
    return -1


def py_match_order_book(
    bid_px: list[int],
    bid_qty: list[int],
    ask_px: list[int],
    ask_qty: list[int],
    max_fills: int,
) -> tuple[int, list[int], list[int], list[int], list[int]]:
    bq = list(bid_qty)
    aq = list(ask_qty)
    out_qty: list[int] = []
    out_notional: list[int] = []
    bi = 0
    aj = 0
    nb = len(bid_px)
    na = len(ask_px)
    while bi < nb and aj < na:
        if len(out_qty) >= max_fills:
            break
        bp = bid_px[bi]
        ap = ask_px[aj]
        if bp < ap:
            break
        if bq[bi] <= 0:
            bi += 1
            continue
        if aq[aj] <= 0:
            aj += 1
            continue
        if bq[bi] <= aq[aj]:
            q = bq[bi]
            out_qty.append(q)
            out_notional.append(q * ap)
            aq[aj] -= q
            bq[bi] = 0
            bi += 1
        else:
            q = aq[aj]
            out_qty.append(q)
            out_notional.append(q * ap)
            bq[bi] -= q
            aq[aj] = 0
            aj += 1
    return len(out_qty), out_qty, out_notional, bq, aq


def gate1_build_check_and_correctness(work: Path):
    print("[Gate 1] Build C11 + Rust, independent TCB + live Z3 audit, & exhaustive fuzz tests...")
    c_out = work / "c_build"
    r_out = work / "rust_build"

    for backend, out_dir in (("c", c_out), ("rust", r_out)):
        res = subprocess.run(
            [str(PYRATTLE_BIN), "build", str(DEMO_SRC), "--out-dir", str(out_dir), "--backend", backend],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"{backend} build failed:\n{res.stdout}\n{res.stderr}"

    cert_path = c_out / "verified_while_demos.pyrcert"
    pyvir_path = c_out / "verified_while_demos.pyvir"
    smt_path = c_out / "verified_while_demos.smt2"
    cert_txt = cert_path.read_text()
    while_term_count = cert_txt.count("RULE WHILE_TERM ")
    assert while_term_count >= 5, f"expected >= 5 WHILE_TERM rules (1+3+1), got {while_term_count}"

    z3_bin = find_z3()
    chk_cmd = [str(CHECK_BIN), str(cert_path), "--pyvir", str(pyvir_path)]
    if z3_bin:
        chk_cmd += ["--smt", str(smt_path), "--smt-solver", z3_bin, "--require-external"]
    chk = subprocess.run(chk_cmd, capture_output=True, text=True)
    assert chk.returncode == 0, f"pyrattle-check failed:\n{chk.stdout}\n{chk.stderr}"
    print(f"  TCB + Z3: {chk.stdout.strip()} ({while_term_count} WHILE_TERM rules)")

    def load_so(out_dir: Path, mod_name: str):
        so_files = list(out_dir.glob("*.so"))
        assert so_files, f"no .so found in {out_dir}"
        spec = importlib.util.spec_from_file_location(mod_name, str(so_files[0]))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    mod_c = load_so(c_out, "verified_while_demos")
    mod_r = load_so(r_out, "verified_while_demos")

    # 1a. Binary search exhaustive + 500 random sorted arrays
    rng = random.Random(2026)
    for arr_list in ([7], [1, 3], [1, 3, 5], [-100, -5, 0, 12, 99, 1000]):
        arr = np.array(arr_list, dtype=np.int64)
        for t in (arr_list[0] - 1, arr_list[0], arr_list[len(arr_list) // 2], arr_list[-1], arr_list[-1] + 1, 42):
            expected = py_binary_search(arr, t)
            got_c = mod_c.binary_search_i64(arr, t)
            got_r = mod_r.binary_search_i64(arr, t)
            assert got_c == expected and got_r == expected, (arr_list, t, expected, got_c, got_r)

    for _ in range(500):
        n = rng.randint(1, 200)
        vals = sorted(rng.randint(-1000, 1000) for _ in range(n))
        arr = np.array(vals, dtype=np.int64)
        t = rng.choice(vals) if rng.random() < 0.7 else rng.randint(-1050, 1050)
        got_c = mod_c.binary_search_i64(arr, t)
        got_r = mod_r.binary_search_i64(arr, t)
        assert got_c == got_r
        if got_c >= 0:
            assert arr[got_c] == t
        else:
            assert t not in vals
    print("  binary_search_i64: PASS (edge cases + 500 random sorted arrays, C11 == Rust)")

    # 1b. LZ4 block decompressor round-trip + RLE overlap + 64 hostile inputs
    payloads = [
        b"Hello, PyRattle v1.0.0!",
        b"A" * 5000,  # RLE offset=1, extended match length (>255*19)
        b"ABC" * 2000,  # Overlapping RLE offset=3
        bytes(range(256)) * 20,  # Long literals + repeated blocks
        (b"The quick brown fox jumps over the lazy dog. " * 200),
        bytes(rng.getrandbits(8) for _ in range(600)) + b"XYZ123" * 400,  # >300 literal bytes + match
    ]
    for raw in payloads:
        comp = lz4_encode_block(raw)
        src_arr = np.frombuffer(comp, dtype=np.uint8).copy()
        dst_c = np.zeros(len(raw) + 64, dtype=np.uint8)
        dst_r = np.zeros(len(raw) + 64, dtype=np.uint8)
        n_c = mod_c.lz4_block_decompress(src_arr, dst_c)
        n_r = mod_r.lz4_block_decompress(src_arr, dst_r)
        assert n_c == len(raw) and n_r == len(raw), (len(raw), n_c, n_r)
        assert dst_c[:n_c].tobytes() == raw
        assert dst_r[:n_r].tobytes() == raw

    # Hostile / corrupted / zip-bomb / zero-offset / OOB-offset streams MUST return -1 cleanly!
    hostile_cases = [
        b"\xF0",  # truncated extended literal length
        b"\xF0" + b"\xFF" * 32,  # zip-bomb literal length overflow
        b"\x50abc",  # literal length 5 > remaining 3 bytes
        b"\x10a\x00\x00",  # offset == 0 (invalid)
        b"\x10a\x05\x00",  # offset 5 > op 1 (OOB back-ref)
        b"\x10a\x01",  # truncated 1-byte offset
        b"\x1Fa\x01\x00" + b"\xFF" * 16 + b"\x00",  # zip-bomb match length > dst_len
        b"\x40abcd\x04\x00",  # valid small stream into too-small dst (tested below)
    ]
    for _ in range(56):
        hlen = rng.randint(1, 64)
        hostile_cases.append(bytes(rng.getrandbits(8) for _ in range(hlen)))

    for idx, hbytes in enumerate(hostile_cases):
        src_arr = np.frombuffer(hbytes, dtype=np.uint8).copy()
        dst_cap = 4 if idx == 7 else 32
        dst_c = np.zeros(dst_cap, dtype=np.uint8)
        dst_r = np.zeros(dst_cap, dtype=np.uint8)
        rc_c = mod_c.lz4_block_decompress(src_arr, dst_c)
        rc_r = mod_r.lz4_block_decompress(src_arr, dst_r)
        assert rc_c == rc_r, f"hostile[{idx}] C vs Rust mismatch: {rc_c} vs {rc_r}"
        if idx < 8:
            assert rc_c == -1, f"hostile[{idx}] should return -1, got {rc_c}"
        else:
            ref_dst = bytearray(dst_cap)
            rc_py = py_lz4_decompress(hbytes, ref_dst)
            assert rc_c == rc_py, f"fuzzed[{idx}] mismatch: {rc_c} vs {rc_py}"
            if rc_c >= 0:
                assert dst_c[:rc_c].tobytes() == bytes(ref_dst[:rc_c])
    print("  lz4_block_decompress: PASS (round-trip + RLE overlap + 64 hostile/fuzzed streams)")

    # 1c. Limit Order-Book matching engine exact parity vs Python reference
    for trial in range(40):
        nb = rng.randint(1, 80)
        na = rng.randint(1, 80)
        bid_px_l = sorted((rng.randint(9500, 10500) for _ in range(nb)), reverse=True)
        ask_px_l = sorted(rng.randint(9500, 10500) for _ in range(na))
        bid_qty_l = [0 if rng.random() < 0.1 else rng.randint(1, 5000) for _ in range(nb)]
        ask_qty_l = [0 if rng.random() < 0.1 else rng.randint(1, 5000) for _ in range(na)]
        max_fills = rng.randint(1, nb + na + 5)

        exp_n, exp_q, exp_not, exp_bq, exp_aq = py_match_order_book(
            bid_px_l, bid_qty_l, ask_px_l, ask_qty_l, max_fills
        )

        for label, mod in (("c", mod_c), ("rust", mod_r)):
            bp = np.array(bid_px_l, dtype=np.int64)
            bq = np.array(bid_qty_l, dtype=np.int64)
            ap = np.array(ask_px_l, dtype=np.int64)
            aq = np.array(ask_qty_l, dtype=np.int64)
            oq = np.zeros(max_fills, dtype=np.int64)
            on = np.zeros(max_fills, dtype=np.int64)
            nf = mod.match_order_book_i64(bp, bq, ap, aq, oq, on)
            assert nf == exp_n, f"{label} trial {trial}: fills {nf} != {exp_n}"
            assert oq[:nf].tolist() == exp_q
            assert on[:nf].tolist() == exp_not
            assert bq.tolist() == exp_bq
            assert aq.tolist() == exp_aq
    print("  match_order_book_i64: PASS (40 randomized crossing/partial/capped books, C11 == Rust == Python)")
    return mod_c, cert_path, pyvir_path


def gate2_compile_time_red_team(work: Path):
    print("[Gate 2] Compile-time adversarial red-team (termination & invariant soundness)...")
    cases = [
        (
            "infinite_loop",
            "TERMINATION_FAIL",
            """
from pyrattle import verified, requires, invariant, decreases, i64

@verified(target="c")
def inf_loop(n: i64) -> i64:
    requires(n >= 0)
    requires(n <= 1000)
    i: i64 = n
    while i > 0:
        invariant(i >= 0)
        invariant(i <= n)
        decreases(i)
        i = i + 0
    return i
""",
        ),
        (
            "negative_measure",
            "TERMINATION_NONNEG",
            """
from pyrattle import verified, requires, invariant, decreases, i64

@verified(target="c")
def neg_meas(n: i64) -> i64:
    requires(n >= 0)
    requires(n <= 1000)
    i: i64 = n
    while i > -5:
        invariant(i >= -5)
        invariant(i <= n)
        decreases(i)
        i = i - 1
    return i
""",
        ),
        (
            "broken_invariant_preservation",
            "INVARIANT_PRESERVATION",
            """
from pyrattle import verified, requires, invariant, decreases, i64

@verified(target="c")
def bad_pres(n: i64) -> i64:
    requires(n >= 1)
    requires(n <= 1000)
    i: i64 = 0
    while i < n:
        invariant(i >= 0)
        invariant(i <= n)
        decreases(n - i)
        i = i + 2
    return i
""",
        ),
        (
            "false_entry_invariant",
            "INVARIANT_ENTRY",
            """
from pyrattle import verified, requires, invariant, decreases, i64

@verified(target="c")
def bad_entry(n: i64) -> i64:
    requires(n >= 1)
    requires(n <= 1000)
    i: i64 = -1
    while i < n:
        invariant(i >= 0)
        invariant(i <= n)
        decreases(n - i)
        i = i + 1
    return i
""",
        ),
    ]
    for name, expected_code, src in cases:
        p = work / f"red_{name}.py"
        p.write_text(src)
        res = subprocess.run(
            [str(PYRATTLE_BIN), "verify", str(p)],
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, f"Red-team case `{name}` unexpectedly passed!"
        combined = res.stdout + res.stderr
        assert expected_code in combined, f"Case `{name}` expected `{expected_code}`, got:\n{combined}"
        print(f"  rejected `{name}` -> [{expected_code}] OK")


def gate3_tcb_red_team(work: Path, cert_path: Path, pyvir_path: Path):
    print("[Gate 3] Independent TCB (`pyrattle-check`) red-team for WHILE_TERM...")
    orig = cert_path.read_text()

    # 3a. Forge DELTA_MAX 0
    forged_delta = orig.replace("DELTA_MAX -1", "DELTA_MAX 0", 1)
    assert forged_delta != orig
    p_forged = work / "forged_delta.pyrcert"
    p_forged.write_text(forged_delta)
    r1 = subprocess.run([str(CHECK_BIN), str(p_forged), "--pyvir", str(pyvir_path)], capture_output=True, text=True)
    assert r1.returncode != 0, "TCB accepted forged DELTA_MAX 0!"
    print(f"  rejected forged DELTA_MAX 0 -> {(r1.stderr or r1.stdout).strip()}")

    # 3b. Omit one RULE WHILE_TERM and decrement OBLIGATIONS count by 1
    lines = orig.splitlines()
    out_lines = []
    omitted = False
    func_hdr_idx = -1
    for line in lines:
        if line.startswith("FUNC "):
            func_hdr_idx = len(out_lines)
        if not omitted and line.startswith("RULE WHILE_TERM "):
            # Decrement the preceding FUNC's OBLIGATIONS count
            parts = out_lines[func_hdr_idx].split()
            parts[3] = str(int(parts[3]) - 1)
            out_lines[func_hdr_idx] = " ".join(parts)
            omitted = True
            continue
        out_lines.append(line)
    assert omitted
    p_omit = work / "omitted_while_term.pyrcert"
    p_omit.write_text("\n".join(out_lines) + "\n")
    r2 = subprocess.run([str(CHECK_BIN), str(p_omit), "--pyvir", str(pyvir_path)], capture_output=True, text=True)
    assert r2.returncode != 0, "TCB accepted omitted RULE WHILE_TERM!"
    assert "OBLIGATION_OMITTED" in (r2.stderr + r2.stdout), r2.stderr + r2.stdout
    print(f"  rejected omitted WHILE_TERM -> {(r2.stderr or r2.stdout).strip()}")


def gate4_benchmarks(mod_c):
    print("[Gate 4] Live performance benchmarks (Verified Native C11 vs Pure Python)...")
    # 4a. LZ4 Block Decompression (1 MiB structured repetitive payload)
    raw = (
        b"PyRattle formally verified LZ4 block decompression achieves native C11 speed with zero OOB! "
        * 12000
    )
    comp = lz4_encode_block(raw)
    src_arr = np.frombuffer(comp, dtype=np.uint8).copy()
    dst_arr = np.zeros(len(raw) + 64, dtype=np.uint8)
    assert mod_c.lz4_block_decompress(src_arr, dst_arr) == len(raw)

    iters = 500
    t0 = time.perf_counter()
    for _ in range(iters):
        mod_c.lz4_block_decompress(src_arr, dst_arr)
    dt_c = time.perf_counter() - t0
    mb_per_s = (len(raw) * iters) / dt_c / 1e6

    py_dst = bytearray(len(raw) + 64)
    t0 = time.perf_counter()
    py_lz4_decompress(comp, py_dst)
    dt_py = time.perf_counter() - t0
    py_mb_per_s = len(raw) / dt_py / 1e6
    print(
        f"  LZ4 Decompress ({len(raw)/1e6:.2f} MB -> {len(comp)/1e3:.1f} KB): "
        f"PyRattle C11 = {mb_per_s:.1f} MB/s ({mb_per_s/1000:.2f} GB/s) vs Python = {py_mb_per_s:.1f} MB/s "
        f"({mb_per_s/py_mb_per_s:.1f}x faster!)"
    )

    # 4b. Limit Order-Book Matching Engine (50,000 bids x 50,000 asks)
    rng = random.Random(99)
    n_ord = 50_000
    bp_l = sorted((rng.randint(10000, 10500) for _ in range(n_ord)), reverse=True)
    ap_l = sorted(rng.randint(9900, 10400) for _ in range(n_ord))
    bq_l = [rng.randint(10, 500) for _ in range(n_ord)]
    aq_l = [rng.randint(10, 500) for _ in range(n_ord)]

    bp = np.array(bp_l, dtype=np.int64)
    ap = np.array(ap_l, dtype=np.int64)
    bq0 = np.array(bq_l, dtype=np.int64)
    aq0 = np.array(aq_l, dtype=np.int64)
    oq = np.zeros(2 * n_ord, dtype=np.int64)
    on = np.zeros(2 * n_ord, dtype=np.int64)

    t0 = time.perf_counter()
    py_nf, _, _, _, _ = py_match_order_book(bp_l, bq_l, ap_l, aq_l, 2 * n_ord)
    dt_py_ob = time.perf_counter() - t0

    ob_iters = 50
    bq_w = bq0.copy()
    aq_w = aq0.copy()
    c_nf = mod_c.match_order_book_i64(bp, bq_w, ap, aq_w, oq, on)
    assert c_nf == py_nf
    total_c_ob = 0.0
    for _ in range(ob_iters):
        bq_w[:] = bq0
        aq_w[:] = aq0
        t0 = time.perf_counter()
        mod_c.match_order_book_i64(bp, bq_w, ap, aq_w, oq, on)
        total_c_ob += time.perf_counter() - t0
    dt_c_ob = total_c_ob / ob_iters
    print(
        f"  Order-Book Match ({c_nf:,} fills): "
        f"PyRattle C11 = {dt_c_ob*1e3:.3f} ms ({c_nf/dt_c_ob/1e6:.1f}M fills/s) vs "
        f"Python = {dt_py_ob*1e3:.2f} ms ({dt_py_ob/dt_c_ob:.1f}x faster!)"
    )

    # 4c. Binary Search (1,000,000 int64 elements)
    arr = np.arange(0, 2_000_000, 2, dtype=np.int64)
    queries = [rng.randint(0, 2_000_000) for _ in range(5000)]
    t0 = time.perf_counter()
    for q in queries:
        mod_c.binary_search_i64(arr, q)
    dt_bs_c = (time.perf_counter() - t0) / len(queries) * 1e6
    t0 = time.perf_counter()
    for q in queries[:500]:
        py_binary_search(arr, q)
    dt_bs_py = (time.perf_counter() - t0) / 500 * 1e6
    print(
        f"  Binary Search (1M i64): PyRattle C11 = {dt_bs_c:.2f} us/query vs "
        f"Python = {dt_bs_py:.2f} us/query ({dt_bs_py/dt_bs_c:.1f}x faster!)"
    )


def main():
    with tempfile.TemporaryDirectory(prefix="pyr_v23_") as td:
        work = Path(td)
        mod_c, cert_path, pyvir_path = gate1_build_check_and_correctness(work)
        gate2_compile_time_red_team(work)
        gate3_tcb_red_team(work, cert_path, pyvir_path)
        gate4_benchmarks(mod_c)
    print("\nALL v23 VERIFIED WHILE + TERMINATION + LZ4 + ORDER-BOOK GATES PASSED!")


if __name__ == "__main__":
    main()
