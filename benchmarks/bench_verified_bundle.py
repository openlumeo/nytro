"""Fresh-process receipt_scan benchmark. Inputs must be trusted and immutable.

After importing nytro, time the first complete load_verified_bundle call,
including lazy imports, lookup, metadata, checker, extension and manifest.
Each arm gets its own byte-compiled package copy on Linux local storage.
The comparison runner uses subprocess.run on trusted, small checker responses.
Its size check is post-capture and is not a production memory bound.
"""
import argparse
import compileall
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ARMS = ("subprocess_stock", "api_stock", "api_optimized")
ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
REFERENCE = """
def _run_checker(checker, bundle_path, timeout):
    import subprocess
    result = subprocess.run(
        [checker, "--bundle", bundle_path], env=_ENV, check=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
    )
    if len(result.stdout) > 4096:
        raise ValueError("oversized response")
    return result.stdout
"""
CHILD = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
import nytro
bundle = sys.argv[2]
start = time.perf_counter_ns()
module = nytro.load_verified_bundle(bundle)
ready = time.perf_counter_ns()
literal, supplementary = module.literal, module.supplementary
a, b = b"hello", b"a" * 4096
t0 = time.perf_counter_ns()
pair = literal(a), supplementary(b)
first_ns = time.perf_counter_ns() - t0
if pair != (1, 0):
    raise RuntimeError(pair)
for fn, cases in (
    (literal, [(b"", 1), (b"\0", 0), (b"\x1f", 0), (b" ", 1), (b"~", 1),
               (b"\x7f", 0), (b"\x80", 1), ("Orca caf\xe9 \u03a9".encode(), 1)]),
    (supplementary, [(b"", 0), (b"\xef\xbf\xbf", 0), (b"\xf0\x90\x80\x80", 1),
                     (b"\xf0\x9f\x98\x80" + b[1:], 1), (b[1:] + b"\xf0\x9f\x98\x80", 1)]),
):
    for value, expected in cases:
        if fn(value) != expected:
            raise RuntimeError((fn, value, expected))
print(ready - start, first_ns)
"""


def fingerprints(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def stage(root, args):
    shutil.copytree(args.proof_dir, root / "proof")
    source = Path(__file__).resolve().parents[1] / "python" / "nytro"
    for arm in ARMS:
        package = root / arm / "nytro"
        shutil.copytree(source, package, ignore=shutil.ignore_patterns("__pycache__", "_bin"))
        binary = package / "_bin" / "nytro-check"
        binary.parent.mkdir()
        shutil.copyfile(args.optimized if arm == "api_optimized" else args.baseline, binary)
        binary.chmod(0o700)
        if arm == "subprocess_stock":
            with (package / "_bundle.py").open("a") as stream:
                stream.write(REFERENCE)
        for name in ("__init__.py", "_bundle.py"):
            if not compileall.compile_file(str(package / name), quiet=1):
                raise RuntimeError(f"cannot compile {name}")
    return root / "proof" / "receipt_scan.nytro-bundle.json"


def measure(root, args):
    bundle = stage(root, args)
    hashes = fingerprints(root)
    rows = []
    rng = random.Random(args.seed)
    for index in range(args.rounds):
        if index % 3 == 0:
            order = list(ARMS)
            rng.shuffle(order)
        for position, arm in enumerate(order, 1):
            cmd = [sys.executable, "-I", "-B", "-c", CHILD, str(root / arm), str(bundle)]
            start = time.perf_counter_ns()
            out = subprocess.check_output(cmd, cwd=root, env=ENV, timeout=15)
            wall = time.perf_counter_ns() - start
            ready, first = map(int, out.split())
            rows.append(dict(round=index + 1, position=position, arm=arm,
                             readiness_us=ready / 1000, first_pair_us=first / 1000,
                             wall_ms=wall / 1e6))
        order = order[1:] + order[:1]
    if fingerprints(root) != hashes:
        raise RuntimeError("staged files changed during benchmark")
    summary = {}
    for arm in ARMS:
        values = [r["readiness_us"] for r in rows if r["arm"] == arm]
        summary[arm] = dict(n=len(values), median_us=statistics.median(values),
                            p95_us=statistics.quantiles(values, n=100, method="inclusive")[94],
                            under_1000us=sum(x < 1000 for x in values))
    return dict(summary=summary, rows=rows, argv=sys.argv, seed=args.seed,
                python=sys.version, platform=platform.platform(), affinity=sorted(os.sched_getaffinity(0)),
                sha256={k: v for k, v in hashes.items() if k.startswith("proof/") or
                        k.endswith(("/nytro-check", "/_bundle.py", "/nytro/__init__.py"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("proof-dir", "baseline", "optimized", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("need at least two rounds")
    with tempfile.TemporaryDirectory() as tmp:
        report = measure(Path(tmp), args)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
