import json
import os
import pathlib
import shutil
import signal
import sys
import tempfile
import time

here = pathlib.Path(__file__).resolve().parent
stage = here.parent
sys.path.insert(0, str(here))
import min_bundle as m

checker = sys.argv[1] if len(sys.argv) > 1 else str(stage / "nytro-check")
proof = sys.argv[2] if len(sys.argv) > 2 else str(stage / "proof")
bundle = str(pathlib.Path(proof) / "receipt_scan.nytro-bundle.json")

mod = m._load(checker, bundle, 2)
assert mod.literal(b"hello") == 1 and mod.literal(bytes([0])) == 0
assert mod.supplementary(b"x" * 4096) == 0 and mod.supplementary(b"x" * 4095 + bytes([240])) == 1
print("full bundle and parity PASS")

with tempfile.TemporaryDirectory() as td:
    d = pathlib.Path(td)
    shutil.copytree(proof, d / "dupe")
    b = d / "dupe/receipt_scan.nytro-bundle.json"
    s = b.read_text()
    b.write_text(s.replace("{", '{\n  "module": "receipt_scan",', 1))
    try:
        m._load(checker, str(b), 2)
    except Exception as e:
        print("duplicate field refused", type(e).__name__)
    else:
        raise AssertionError("duplicate accepted")

    shutil.copytree(proof, d / "changed")
    b = d / "changed/receipt_scan.nytro-bundle.json"
    meta = json.loads(b.read_text())
    so = d / "changed" / meta["so_filename"]
    raw = bytearray(so.read_bytes())
    raw[-1] ^= 1
    so.write_bytes(raw)
    try:
        m._load(checker, str(b), 2)
    except Exception as e:
        print("changed extension refused", type(e).__name__)
    else:
        raise AssertionError("changed extension accepted")

    fake = d / "fake"
    fake.write_text('#!/bin/sh\nprintf "BUNDLE VERIFIED OK: wrong\\n"\n')
    fake.chmod(0o700)
    try:
        m._load(str(fake), bundle, 2)
    except Exception as e:
        print("wrong checker refused", type(e).__name__)
    else:
        raise AssertionError("wrong checker accepted")

    hang = d / "hang"
    hang.write_text("#!/bin/sh\nexec /bin/sleep 5\n")
    hang.chmod(0o700)
    before = set(os.listdir("/proc/self/fd"))
    t = time.monotonic()
    try:
        m._run_checker(str(hang), bundle, 0.15)
    except TimeoutError:
        pass
    else:
        raise AssertionError("hung checker accepted")
    elapsed = time.monotonic() - t
    assert elapsed < 2 and set(os.listdir("/proc/self/fd")) == before
    print("timeout killed/reaped and fd stable", round(elapsed, 3))

    old = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        try:
            m._run_checker(checker, bundle, 2)
        except RuntimeError as e:
            print("unsafe SIGCHLD refused", str(e))
        else:
            raise AssertionError("unsafe SIGCHLD accepted")
    finally:
        signal.signal(signal.SIGCHLD, old)

import _signal

assert _signal.getsignal(signal.SIGCHLD) == signal.getsignal(signal.SIGCHLD) and callable(_signal.pidfd_send_signal)
print("SIGNAL_EQUIVALENCE_PASS; all denial controls PASS")
