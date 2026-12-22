#!/usr/bin/env python3
"""PyRattle v3.0.0 Gate: `RULE CONSTANT_TIME` (22nd Proof Rule) & Verified Constant-Time Crypto Stdlib.

Gates:
  1. `examples/verified_crypto_ct.py` verifies with 4/4 `RULE CONSTANT_TIME` obligations,
     passes independent zero-compiler-trust `pyrattle-check`, and passes Z3 `unsat` (if z3 installed).
  2. Cryptographic bit-exactness of `pyrattle.stdlib.crypto` (`ct_memeq`, `ct_select`,
     RFC 8439 Section 2.3.2 `chacha20_block`, FIPS 180-4 `sha256`, RFC 2104 `hmac_sha256`).
  3. Red-team side-channel rejections (`CONSTANT_TIME_VIOLATION`):
     - Secret-dependent `if` branch (control-flow timing leak)
     - Secret-dependent array lookup / S-box index (cache-timing leak)
     - Secret-dependent hardware division (`//` / `%`)
     - Loop-carried secret taint into a branch
  4. Independent TCB (`pyrattle-check`) red-team tamper rejections:
     - Omitted `RULE CONSTANT_TIME` -> `OBLIGATION_OMITTED`
     - Wrong `SECRETS` count -> `WITNESS_MISMATCH`
     - Forged `RULE CONSTANT_TIME` on secret-branching PyVIR -> `WITNESS_FABRICATED`
"""

from __future__ import annotations

import hashlib
import hmac
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from pyrattle.stdlib import crypto  # noqa: E402

CLI = str(ROOT / "target" / "release" / "pyrattle")
CHECKER = str(ROOT / "target" / "release" / "pyrattle-check")


def main() -> None:
    print("=== PyRattle v3.0.0: RULE CONSTANT_TIME & Verified Constant-Time Crypto Suite ===")

    # -------------------------------------------------------------------------
    # Gate 1: Verify examples/verified_crypto_ct.py + pyrattle-check + Z3
    # -------------------------------------------------------------------------
    print("[Gate 1/4] Verifying examples/verified_crypto_ct.py (RULE CONSTANT_TIME + TCB + Z3)...")
    with tempfile.TemporaryDirectory(prefix="pyrattle_v56_") as td:
        out_dir = Path(td)
        r = subprocess.run(
            [CLI, "verify", str(ROOT / "examples" / "verified_crypto_ct.py"), "--out-dir", str(out_dir)],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, f"verify failed:\n{r.stdout}\n{r.stderr}"
        cert_p = out_dir / "verified_crypto_ct.pyrcert"
        vir_p = out_dir / "verified_crypto_ct.pyvir"
        smt_p = out_dir / "verified_crypto_ct.smt2"
        cert_txt = cert_p.read_text(encoding="utf-8")
        ct_lines = [ln.strip() for ln in cert_txt.splitlines() if "RULE CONSTANT_TIME" in ln]
        assert len(ct_lines) == 4, f"Expected 4 RULE CONSTANT_TIME lines, got {ct_lines}"

        r_chk = subprocess.run([CHECKER, str(cert_p), "--pyvir", str(vir_p)], capture_output=True, text=True)
        assert r_chk.returncode == 0 and "VERIFIED OK" in r_chk.stdout, r_chk.stderr

        z3_bin = shutil.which("z3")
        z3_note = "z3 not installed"
        if z3_bin:
            rz = subprocess.run([z3_bin, str(smt_p)], capture_output=True, text=True)
            assert rz.returncode == 0, rz.stderr
            lines = [ln.strip() for ln in rz.stdout.splitlines() if ln.strip()]
            assert all(ln == "unsat" for ln in lines), f"Z3 non-unsat: {lines}"
            z3_note = f"Z3 {len(lines)}/{len(lines)} unsat"
        print(f"  PASS: 4/4 RULE CONSTANT_TIME proved & TCB-audited ({z3_note})")

        # ---------------------------------------------------------------------
        # Gate 4 (reusing cert_txt / vir_p): Independent TCB tamper red-team!
        # ---------------------------------------------------------------------
        print("[Gate 4/4 preview -> running TCB tamper attacks on verified_crypto_ct]...")
        # 4a. Omitted RULE CONSTANT_TIME
        bad_omit = out_dir / "omit.pyrcert"
        # Decrement first FUNC OBLIGATIONS count by 1 and remove first RULE CONSTANT_TIME
        import re
        omit_txt, n_sub = re.subn(
            r"^[ \t]*RULE CONSTANT_TIME SECRETS 2[^\n]*\n", "", cert_txt, count=1, flags=re.MULTILINE
        )
        assert n_sub == 1, "Failed to strip RULE CONSTANT_TIME line"
        m_fn = re.search(r"FUNC ct_memeq OBLIGATIONS (\d+)", omit_txt)
        assert m_fn
        old_n = int(m_fn.group(1))
        omit_txt = omit_txt.replace(f"FUNC ct_memeq OBLIGATIONS {old_n}", f"FUNC ct_memeq OBLIGATIONS {old_n - 1}", 1)
        bad_omit.write_text(omit_txt, encoding="utf-8")
        r_omit = subprocess.run([CHECKER, str(bad_omit), "--pyvir", str(vir_p)], capture_output=True, text=True)
        assert r_omit.returncode != 0 and "OBLIGATION_OMITTED" in r_omit.stderr, r_omit.stderr

        # 4b. Wrong SECRETS count -> WITNESS_MISMATCH
        bad_cnt = out_dir / "bad_cnt.pyrcert"
        bad_cnt.write_text(
            cert_txt.replace("RULE CONSTANT_TIME SECRETS 2", "RULE CONSTANT_TIME SECRETS 1", 1),
            encoding="utf-8",
        )
        r_cnt = subprocess.run([CHECKER, str(bad_cnt), "--pyvir", str(vir_p)], capture_output=True, text=True)
        assert r_cnt.returncode != 0 and "WITNESS_MISMATCH" in r_cnt.stderr, r_cnt.stderr

        # 4c. Forged RULE CONSTANT_TIME on a PyVIR function containing a secret branch -> WITNESS_FABRICATED
        forged_vir = out_dir / "forged.pyvir"
        forged_vir_txt = (
            "pyvir v1 module forged_ct\n"
            "fn bad_ct(k: Secret[i64]) -> i64 {\n"
            "  requires (k >= 0);\n"
            "  if (k == 1) {\n"
            "    return 1;\n"
            "  }\n"
            "  return 0;\n"
            "}\n"
        )
        forged_vir.write_text(forged_vir_txt, encoding="utf-8")
        sha_forged = hashlib.sha256(forged_vir_txt.encode("utf-8")).hexdigest()
        forged_cert = out_dir / "forged.pyrcert"
        forged_cert.write_text(
            f"PYRATTLE_CERT v1\nMODULE forged_ct\nPYVIR_SHA256 {sha_forged}\n"
            "FUNC bad_ct OBLIGATIONS 2\n"
            "  RULE NON_VACUOUS WITNESS k=0 CHECKS k>=0\n"
            "  RULE CONSTANT_TIME SECRETS 1 BRANCH_FREE 1 INDEX_FREE 1 DIV_FREE 1\n"
            "END_FUNC\n",
            encoding="utf-8",
        )
        r_forged = subprocess.run([CHECKER, str(forged_cert), "--pyvir", str(forged_vir)], capture_output=True, text=True)
        assert r_forged.returncode != 0 and "WITNESS_FABRICATED" in r_forged.stderr, r_forged.stderr
        print("  PASS: TCB rejected omitted, mismatched-count, and forged CONSTANT_TIME certs")

    # -------------------------------------------------------------------------
    # Gate 2: Real RFC 8439 ChaCha20 + FIPS 180-4 SHA-256 + RFC 2104 HMAC-SHA256
    # -------------------------------------------------------------------------
    print("[Gate 2/4] Bit-exact RFC 8439 ChaCha20, FIPS 180-4 SHA-256, HMAC-SHA256, ct_memeq, ct_select...")
    assert crypto.ct_memeq(b"super-secret-mac-tag-32bytes!!!!", b"super-secret-mac-tag-32bytes!!!!") is True
    assert crypto.ct_memeq(b"super-secret-mac-tag-32bytes!!!!", b"super-secret-mac-tag-32bytes!!!?") is False
    assert crypto.ct_select(True, b"SECRET_A", b"SECRET_B") == b"SECRET_A"
    assert crypto.ct_select(False, b"SECRET_A", b"SECRET_B") == b"SECRET_B"

    # RFC 8439 Section 2.3.2 official test vector!
    rfc_key = bytes(range(32))
    rfc_nonce = bytes.fromhex("000000090000004a00000000")
    rfc_expected = bytes.fromhex(
        "10f1e7e4d13b5915500fdd1fa32071c4"
        "c7d1f4c733c068030422aa9ac3d46c4e"
        "d2826446079faa0914c2d705d98b02a2"
        "b5129cd1de164eb9cbd083e8a2503c4e"
    )
    got_chacha = crypto.chacha20_block(rfc_key, rfc_nonce, counter=1)
    assert got_chacha == rfc_expected, f"RFC 8439 mismatch:\ngot={got_chacha.hex()}\nexp={rfc_expected.hex()}"

    # FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256 vs Python hashlib/hmac
    for msg in (b"", b"abc", b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", bytes(range(256)) * 4):
        assert crypto.sha256(msg) == hashlib.sha256(msg).digest(), f"SHA-256 mismatch for len={len(msg)}"
        for key in (b"key", b"\x0b" * 20, b"K" * 100):
            assert crypto.hmac_sha256(key, msg) == hmac.new(key, msg, hashlib.sha256).digest()
    print("  PASS: RFC 8439 ChaCha20, FIPS 180-4 SHA-256, RFC 2104 HMAC-SHA256, ct_memeq & ct_select 100% bit-exact")

    # -------------------------------------------------------------------------
    # Gate 3: Red-team side-channel rejections by compiler (`CONSTANT_TIME_VIOLATION`)
    # -------------------------------------------------------------------------
    print("[Gate 3/4] Red-team side-channel attacks (secret branch, S-box index, div, loop-carried taint)...")
    bad_kernels = {
        "secret_branch": """
from pyrattle import Secret, Slice, i64, requires, u8, verified
@verified
def leaky_eq(a: Secret[Slice[u8]], b: Secret[Slice[u8]]) -> i64:
    requires(len(a) >= 1)
    requires(len(b) == len(a))
    n: i64 = len(a)
    for i in range(0, n):
        if i64(a[i]) != i64(b[i]):
            return 0
    return 1
""",
        "secret_sbox_index": """
from pyrattle import Secret, Slice, i64, requires, u8, verified
@verified
def leaky_sbox(key: Secret[Slice[u8]], sbox: Slice[u8]) -> i64:
    requires(len(key) == 16)
    requires(len(sbox) == 256)
    acc: i64 = 0
    for i in range(0, 16):
        idx: i64 = i64(key[i])
        acc = acc ^ i64(sbox[idx])
    return acc
""",
        "secret_div": """
from pyrattle import Secret, Slice, i64, requires, u8, verified
@verified
def leaky_div(key: Secret[Slice[u8]]) -> i64:
    requires(len(key) == 16)
    acc: i64 = 0
    for i in range(0, 16):
        acc = acc ^ (i64(key[i]) // 7)
    return acc
""",
        "loop_carried_taint": """
from pyrattle import Secret, Slice, i64, requires, u8, verified
@verified
def leaky_loop(key: Secret[Slice[u8]]) -> i64:
    requires(len(key) == 16)
    t: i64 = 0
    for i in range(0, 16):
        if t == 1:
            return 1
        t = i64(key[i]) & 1
    return 0
""",
    }
    with tempfile.TemporaryDirectory(prefix="pyrattle_v56_rt_") as td:
        for name, src in bad_kernels.items():
            p = Path(td) / f"{name}.py"
            p.write_text(src, encoding="utf-8")
            r = subprocess.run([CLI, "verify", str(p), "--out-dir", td], capture_output=True, text=True)
            assert r.returncode != 0 and "CONSTANT_TIME_VIOLATION" in (r.stdout + r.stderr), (
                f"Expected CONSTANT_TIME_VIOLATION for {name}, got rc={r.returncode}:\n{r.stdout}\n{r.stderr}"
            )
    print("  PASS: All 4 side-channel attack kernels rejected with CONSTANT_TIME_VIOLATION")
    print("\nALL v56 RULE CONSTANT_TIME & CRYPTO STDLIB GATES PASSED!")


if __name__ == "__main__":
    main()
