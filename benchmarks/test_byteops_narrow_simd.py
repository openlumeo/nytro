"""End-to-end differential, Z3 TV, and narrow-SIMD lowering tests for `nytro.stdlib.byteops`."""
from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from nytro import MutSlice, Slice, i64, requires, u8, verified
from nytro.stdlib import byteops
from nytro.translation_validation import validate_pyvir_to_c11


def _find_nytro_bin() -> str:
    env_bin = os.environ.get("NYTRO_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for rel in ("target/release/nytro", "target/debug/nytro"):
        cand = ROOT / rel
        if cand.is_file():
            return str(cand)
    return "nytro"


def check_scanlines(rng: random.Random) -> None:
    checks = 0
    for width in (1, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 65, 257):
        height = 11
        pitch = 4 * width
        ws = byteops.RGBA8Scanlines(width, height)
        for trial in range(5):
            key = (0, 255, 0) if trial == 0 else tuple(rng.randrange(256) for _ in range(3))
            tol = (12, 0, 127, 200, 255)[trial]
            cutoff = (8, 0, 127, 254, 255)[trial]
            original = bytearray(rng.randbytes(height * pitch))
            original[:8] = bytes((*key, 255, *key, 8))
            raw = bytearray()
            expected = bytearray(original)
            for y in range(height):
                mode = (trial + y) % 5
                raw.append(mode)
                for i in range(pitch):
                    j = y * pitch + i
                    a = original[j - 4] if i >= 4 else 0
                    b = original[j - pitch] if y else 0
                    c = original[j - pitch - 4] if y and i >= 4 else 0
                    paeth = min((a, b, c), key=lambda v: abs(a + b - c - v))
                    raw.append((original[j] - (0, a, b, (a + b) // 2, paeth)[mode]) & 255)
            for i in range(0, len(original), 4):
                if original[i + 3] <= cutoff or max(abs(original[i + k] - key[k]) for k in range(3)) <= tol:
                    expected[i : i + 4] = bytes(4)
            counts = (expected[3::4].count(0), sum(0 < a < 255 for a in expected[3::4]))
            ws.filtered[:] = raw
            assert ws.restore() == (original, None)
            ws.filtered[:] = raw
            assert ws.restore(key, tol, alpha_cutoff=cutoff) == (expected, counts)
            target = bytearray(len(original) + 2)
            assert (
                byteops.rgba_key_into(
                    bytes(original), memoryview(target)[1:-1], key, tol, alpha_cutoff=cutoff
                )
                == counts
            )
            assert target == bytes(1) + expected + bytes(1)
            checks += 3
        ws.filtered[:] = raw
        ws.filtered[-pitch - 1] = 5
        try:
            ws.restore()
        except ValueError:
            checks += 1
        else:
            raise AssertionError("invalid filter accepted")
    for dims in ((0, 1), (1, 65537), (5000, 5000)):
        try:
            byteops.RGBA8Scanlines(*dims)
        except ValueError:
            checks += 1
        else:
            raise AssertionError("invalid dimensions accepted")
    print(f"[Gate 1/4] PASS: {checks} scanline, source-copy & rejection cases verified")


def check_byteops_parity(rng: random.Random) -> None:
    cases = 0
    for n in (0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 513, 4099):
        for cutoff in (0, 8, 127, 254, 255):
            src = rng.randbytes(4 * n)
            data = bytearray(b"x" + src + b"y")
            view = memoryview(data)[1:-1]
            lo = tuple(rng.randrange(128) for _ in range(3))
            hi = tuple(rng.randrange(128, 256) for _ in range(3))
            ref = bytearray(src)
            lum = bytearray()
            for j in range(0, len(src), 4):
                r, g, b, a = src[j : j + 4]
                lum.append((77 * r + 150 * g + 29 * b + 128) >> 8)
                if a <= cutoff or all(lo[k] <= src[j + k] <= hi[k] for k in range(3)):
                    ref[j : j + 4] = bytes(4)
            counts = byteops.rgba_box_inplace(view, lo, hi, alpha_cutoff=cutoff)
            assert data == b"x" + ref + b"y"
            assert counts == (ref[3::4].count(0), sum(0 < v < 255 for v in ref[3::4]))
            out = bytearray(n)
            got = byteops.rgba_luma_into(src, out, cutoff)
            assert out == lum and got == (sum(v >= cutoff for v in lum), src[3::4].count(0))
            left, right = src[::4], src[1::4]
            diff = [abs(a - b) for a, b in zip(left, right)]
            got = byteops.sensor_difference_into(left, right, out, cutoff)
            assert out == bytes(255 if d > cutoff else 0 for d in diff)
            assert got == (sum(d > cutoff for d in diff), sum(diff))
            cases += 3

    from nytro.stdlib._rows import reconstruct

    rows_checked = 0
    for size in (0, 1, 3, 4, 5, 8, 28, 31, 32, 33, 36, 44, 48, 64, 80, 260, 4096):
        for mode in range(5):
            source = rng.randbytes(size)
            above = rng.randbytes(size)
            ref = bytearray(source)
            for i in range(size):
                a = ref[i - 4] if i >= 4 else 0
                b = above[i]
                c = above[i - 4] if i >= 4 else 0
                paeth = min((a, b, c), key=lambda x: abs(a + b - c - x))
                ref[i] = (ref[i] + (0, a, b, (a + b) // 2, paeth)[mode]) & 255
            data = bytearray(b"x" + source + b"y")
            assert reconstruct(memoryview(data)[1:-1], above, mode) == size
            assert data == b"x" + ref + b"y"
            rows_checked += 1

    for bad in (b"1234", bytearray(3), memoryview(bytearray(16))[::2]):
        try:
            byteops.rgba_box_inplace(bad, (0, 0, 0), (255, 255, 255))
        except (TypeError, ValueError):
            continue
        raise AssertionError("accepted unsupported buffer")

    print(
        f"[Gate 2/4] PASS: {cases} byteops parity cases, {rows_checked} PNG row filter checks & 3 buffer rejections verified"
    )


def check_custom_user_kernel(rng: random.Random) -> None:
    @verified(backend="c")
    def rgb3_threshold(rgb: Slice[u8], mask: MutSlice[u8], n: i64, thr: i64) -> i64:
        requires(0 <= n <= 100000000)
        requires(len(rgb) == 3 * n)
        requires(len(mask) == n)
        requires(0 <= thr <= 255)
        hits: i64 = 0
        for i in range(0, n):
            k: i64 = 3 * i
            s: i64 = (i64(rgb[k]) + i64(rgb[k + 1]) + i64(rgb[k + 2])) >> 2
            if s >= thr:
                mask[i] = u8(255)
                hits += 1
            else:
                mask[i] = u8(0)
        return hits

    for n in (0, 1, 15, 31, 65, 1025):
        rgb = rng.randbytes(3 * n)
        mask = bytearray(n)
        hits = rgb3_threshold(rgb, mask, n, 120)
        exp_mask = bytearray()
        exp_hits = 0
        for i in range(n):
            s = (rgb[3 * i] + rgb[3 * i + 1] + rgb[3 * i + 2]) >> 2
            if s >= 120:
                exp_mask.append(255)
                exp_hits += 1
            else:
                exp_mask.append(0)
        assert hits == exp_hits and mask == exp_mask
    print("[Gate 3/4] PASS: Custom 3-channel user kernel (`rgb3_threshold`) verified with 0-bit parity")


def check_lowering_and_z3_tv() -> None:
    nytro_bin = _find_nytro_bin()
    stdlib_dir = ROOT / "python" / "nytro" / "stdlib"
    modules = [
        ("_rgba_kernel.py", 1),
        ("_copy_box.py", 1),
        ("_byte_kernels.py", 2),
        ("_rows.py", 1),  # mode==2 Up filter lowers; mode==1/3/4 recurrences stay scalar
    ]
    total_expr = 0
    total_loop = 0
    with tempfile.TemporaryDirectory(prefix="nytro_byteops_tv_") as td_s:
        td = Path(td_s)
        for fname, expected_ns_loops in modules:
            src_path = stdlib_dir / fname
            out_d = td / src_path.stem
            subprocess.run([nytro_bin, "build", str(src_path), "--out-dir", str(out_d)], check=True, capture_output=True)
            subprocess.run(
                [nytro_bin, "build", str(src_path), "--out-dir", str(out_d), "--emit-c-lib"],
                check=True,
                capture_output=True,
            )
            abi3_c = out_d / f"{src_path.stem}_abi3.c"
            nat_c = out_d / f"{src_path.stem}_native.c"
            pyvir = out_d / f"{src_path.stem}.pyvir"
            c_txt = abi3_c.read_text(encoding="utf-8")
            got_loops = c_txt.count("General verified narrow-width SIMD + branchless if-converted byte loop")
            assert got_loops == expected_ns_loops, f"{fname}: expected {expected_ns_loops} narrow-SIMD loops, got {got_loops}"
            for c_path in (abi3_c, nat_c):
                rep = validate_pyvir_to_c11(str(pyvir), str(c_path))
                total_expr += rep.expressions_proved_unsat
                total_loop += rep.loop_bounds_proved_unsat
    print(
        f"[Gate 4/4] PASS: All 4 stdlib byte modules lowered via narrow_simd & proved by Z3 TV "
        f"({total_expr} expr VCs + {total_loop} loop-bound VCs unsat across abi3 + native)"
    )


def main() -> None:
    print("=== Nytro Verified Narrow-Width SIMD & `nytro.stdlib.byteops` Suite ===")
    check_scanlines(random.Random(1712))
    check_byteops_parity(random.Random(731))
    check_custom_user_kernel(random.Random(2026))
    check_lowering_and_z3_tv()
    print("\nALL 4/4 BYTEOPS & VERIFIED NARROW-WIDTH SIMD GATES PASSED!")


if __name__ == "__main__":
    main()
