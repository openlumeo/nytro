import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import time

here = pathlib.Path(__file__).resolve().parent
stage = here.parent
sys.path.insert(0, str(here))
import _nytro_launch

checker = sys.argv[1] if len(sys.argv) > 1 else str(stage / "nytro-check")
bundle = sys.argv[2] if len(sys.argv) > 2 else str(stage / "proof" / "receipt_scan.nytro-bundle.json")

before = set(os.listdir("/proc/self/fd"))
x = _nytro_launch.run(checker, bundle, 2)
assert x.startswith(b"BUNDLE VERIFIED OK:") and b"witnesses_bound=true" in x
cli = subprocess.run([checker, "--bundle", bundle], capture_output=True, check=True).stdout
assert cli.startswith(b"BUNDLE VERIFIED OK:")
print("valid proof accepted", len(x))

with tempfile.TemporaryDirectory() as d:
    p = d + "/fake.py"

    def fake(body):
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("#!" + sys.executable + " -I\nimport os,time\n" + body + "\n")
        os.chmod(p, 0o700)

    fake("time.sleep(5)")
    t = time.monotonic()
    try:
        _nytro_launch.run(p, bundle, 0.1)
    except TimeoutError:
        pass
    else:
        raise AssertionError("hang accepted")
    assert time.monotonic() - t < 2

    fake("os.write(1,b'x'*131072)")
    try:
        _nytro_launch.run(p, bundle, 0.1)
    except TimeoutError:
        pass
    else:
        raise AssertionError("flood accepted")

    fake("os.write(1,b'x'*5000)")
    try:
        _nytro_launch.run(p, bundle, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("oversized accepted")

assert set(os.listdir("/proc/self/fd")) == before
old = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
try:
    try:
        _nytro_launch.run(checker, bundle, 1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("ignored SIGCHLD accepted")
finally:
    signal.signal(signal.SIGCHLD, old)
print("timeouts, oversize, SIGCHLD, fd cleanup passed")
