#!/usr/bin/env python3
"""Paired fresh-process and first-verification benchmark for Nytro startup.

Run on Linux CPython 3.14. Each child starts a fresh interpreter and, after
its import/setup boundary, runs the full independent verifier before loading
the extension. The parent measures dispatch through the child's flushed READY
record. Functional parity runs afterwards and must pass before a row qualifies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import select
import statistics
import subprocess
import sys
import time
from pathlib import Path

ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
DEFAULT_ARMS = ("stock", "nosite", "slim", "native", "embed")

# Deliberately emit READY before functional checks. The outer launch-to-ready
# clock measures process startup and verified loading. The second clock starts
# after the same arm-specific imports and ends when the full gate returns.
CHILD = r'''
import importlib.util, json, os, sys, time
mode, root, bundle, native_dir = sys.argv[1:]
sys.path.insert(0, os.path.join(root, "python"))
checker = os.environ["NYTRO_NYTRO_CHECK_BIN"]
if mode in ("stock", "nosite"):
    import nytro
    loader = lambda: nytro.load_verified_bundle(bundle)
else:
    # Loading the module file directly avoids executing nytro/__init__.py.
    # _bundle.py has no relative imports, so its full gate stays identical.
    spec = importlib.util.spec_from_file_location("nytro_bundle_bench", os.path.join(root, "python", "nytro", "_bundle.py"))
    _bundle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_bundle)
    loader = lambda: _bundle._load(checker, bundle, 2.0)
if mode == "native":
    sys.path.insert(0, native_dir)
    import _nytro_launch
    _bundle._run_checker = _nytro_launch.run
    loader = lambda: _bundle._load(checker, bundle, 2.0)
elif mode == "embed":
    sys.path.insert(0, native_dir)
    import _nytro_launch
    _bundle._run_checker = _nytro_launch.run
    loader = lambda: _bundle._load(checker, bundle, 2.0)
if mode not in ("stock", "nosite", "slim", "native", "embed"):
    raise ValueError(mode)
t0 = time.perf_counter_ns()
module = loader()
t_ready = time.perf_counter_ns()
print(json.dumps({"event":"READY", "internal_ready_ns": t_ready-t0,
    "pid":os.getpid(), "module_path":module.__file__,
    "manifest":module.__nytro_manifest__()}, separators=(",", ":")), flush=True)
literal, supplementary = module.literal, module.supplementary
cases = ((literal, [(b"hello",1),(b"",1),(b"\x00",0),(b"\x1f",0),(b" ",1),
                    (b"~",1),(b"\x7f",0),(b"\x80",1),("Orca caf\xe9 \u03a9".encode(),1)]),
         (supplementary, [(b"",0),(b"\xef\xbf\xbf",0),(b"\xf0\x90\x80\x80",1),
                          (b"\xf0\x9f\x98\x80"+b"a"*4095,1),
                          (b"a"*4095+b"\xf0\x9f\x98\x80",1)]))
for fn, inputs in cases:
    for value, expected in inputs:
        if fn(value) != expected:
            raise RuntimeError("post-ready parity failure")
print(json.dumps({"event":"DONE", "parity":True}, separators=(",", ":")), flush=True)
'''


def digest_tree(paths: list[Path]) -> dict[str, str]:
    result = {}
    for root in paths:
        if not root.exists():
            continue
        items = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for p in items:
            key = str(p.resolve())
            result[key] = hashlib.sha256(p.read_bytes()).hexdigest()
    return result


def quantile(values: list[float], p: float) -> float:
    values = sorted(values)
    x = (len(values) - 1) * p
    i = int(x)
    return values[i] + (x - i) * (values[min(i + 1, len(values) - 1)] - values[i])


def command_for(arm: str, script: Path, root: Path, bundle: Path, native_dir: Path, embed_dir: Path) -> list[str]:
    if arm == "embed":
        exe = embed_dir / "fastpy"
        if not exe.is_file():
            raise FileNotFoundError(f"embed arm requires {exe}")
        return [str(exe), str(script), arm, str(root), str(bundle), str(native_dir)]
    exe = sys.executable
    flags = ["-I", "-B"] + (["-S"] if arm in ("nosite", "slim", "native") else [])
    return [exe, *flags, str(script), arm, str(root), str(bundle), str(native_dir)]


def run_one(arm: str, command: list[str], cwd: Path, env: dict[str, str], timeout: float) -> dict:
    start = time.perf_counter_ns()
    proc = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, close_fds=True)
    assert proc.stdout is not None and proc.stderr is not None
    sel = select.poll()
    sel.register(proc.stdout.fileno(), select.POLLIN | select.POLLHUP | select.POLLERR)
    deadline = time.monotonic() + timeout
    buf = bytearray()
    try:
        while b"\n" not in buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not sel.poll(max(1, int(remaining * 1000))):
                raise TimeoutError(f"{arm} READY timeout")
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                raise RuntimeError(f"{arm} exited before READY: {proc.stderr.read(8192)!r}")
            buf.extend(chunk)
            if len(buf) > 8192:
                raise ValueError("oversized READY protocol")
        t_ready = time.perf_counter_ns()
        line, rest = bytes(buf).split(b"\n", 1)
        ready = json.loads(line)
        if ready.get("event") != "READY" or not isinstance(ready.get("internal_ready_ns"), int):
            raise ValueError(f"bad READY from {arm}: {ready!r}")
        tail, err = proc.communicate(timeout=max(0.01, deadline - time.monotonic()))
        if proc.returncode:
            raise RuntimeError(f"{arm} parity/exit failed ({proc.returncode}): {err[:4096]!r}")
        messages = [json.loads(x) for x in (rest + tail).splitlines() if x]
        if messages != [{"event":"DONE", "parity":True}]:
            raise ValueError(f"bad post-ready functional result from {arm}: {messages!r}")
        t_exit = time.perf_counter_ns()
        return {"arm":arm, "pid":ready["pid"], "launch_to_ready_us":(t_ready-start)/1000,
            "internal_verified_ready_us":ready["internal_ready_ns"]/1000,
            "process_total_to_parity_exit_us":(t_exit-start)/1000,
            "ready_to_parity_exit_us":(t_exit-t_ready)/1000,
            "manifest":ready["manifest"], "parity":True, "returncode":proc.returncode}
    except BaseException:
        if proc.poll() is None:
            proc.kill()
        try:
            proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise


def benchmark(args) -> dict:
    if sys.platform != "linux" or sys.version_info[:2] < (3, 14):
        raise RuntimeError("requires Linux CPython 3.14+")
    stage_root = args.root.resolve()
    root = stage_root
    if not (root / "python" / "nytro").is_dir() and (root / "ready" / "python" / "nytro").is_dir():
        root = root / "ready"
    proof = root / "proof"
    if not proof.is_dir() and (stage_root / "proof").is_dir():
        proof = stage_root / "proof"
    if not proof.is_dir() and (stage_root / "fixture" / "proof").is_dir():
        proof = stage_root / "fixture" / "proof"
    bundle = proof / "receipt_scan.nytro-bundle.json"
    checker = root / "nytro-check"
    if not checker.is_file() and (stage_root / "nytro-check").is_file():
        checker = stage_root / "nytro-check"
    native_dir = root / "launcher"
    if not native_dir.is_dir() and (stage_root / "launcher").is_dir():
        native_dir = stage_root / "launcher"
    embed_dir = root / "embed"
    if not embed_dir.is_dir() and (stage_root / "embed").is_dir():
        embed_dir = stage_root / "embed"
    script = root / ".native-startup-child.py"
    script.write_text(CHILD, encoding="utf-8")
    for p in (root / "python" / "nytro", bundle, checker):
        if not p.exists():
            raise FileNotFoundError(p)
    env = {**ENV, "NYTRO_NYTRO_CHECK_BIN": str(checker.resolve())}
    exe_versions = {"python": sys.version, "platform": platform.platform(),
        "affinity":sorted(os.sched_getaffinity(0)), "argv":sys.argv}
    watched = [root / "python" / "nytro", proof, checker, native_dir, embed_dir, script]
    before = digest_tree(watched)
    rng = random.Random(args.seed)
    arms = list(args.arms)
    rows = []
    for rnd in range(1, args.rounds + 1):
        order = arms[:]
        rng.shuffle(order)
        for pos, arm in enumerate(order, 1):
            command = command_for(arm, script, root, bundle, native_dir, embed_dir)
            row = run_one(arm, command, root, env, args.timeout)
            row.update(round=rnd, position=pos)
            rows.append(row)
    after = digest_tree(watched)
    if before != after:
        raise RuntimeError("benchmark inputs changed during run")
    summary = {}
    for arm in arms:
        group = [r for r in rows if r["arm"] == arm]
        summary[arm] = {k:{"n":len(group), "median_us":statistics.median(r[k] for r in group),
            "p95_us":quantile([r[k] for r in group],.95), "max_us":max(r[k] for r in group),
            "under_1000us":sum(r[k] < 1000 for r in group)}
            for k in ("launch_to_ready_us", "internal_verified_ready_us", "process_total_to_parity_exit_us")}
    return {"schema":"nytro.native-startup-bench.v1", "summary":summary, "rows":rows,
        "inputs_sha256":before, "execution":exe_versions, "rounds":args.rounds,
        "seed":args.seed, "timeout_s":args.timeout,
        "clock":"parent perf_counter_ns immediately before Popen through first flushed READY; child perf_counter_ns after imports to verified return",
        "scope":"each row uses new interpreter, new independent checker execution, full nytro-check --bundle and verified extension manifest; parity follows READY before row accepted"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--rounds", type=int, default=60)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=DEFAULT_ARMS, default=list(DEFAULT_ARMS))
    p.add_argument("--timeout", type=float, default=8.0)
    args = p.parse_args()
    if args.rounds < 2 or args.timeout <= 0 or len(args.arms) != len(set(args.arms)):
        p.error("rounds >= 2, positive timeout and unique arms required")
    report = benchmark(args)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
