#!/usr/bin/env python3
"""Fresh-process CLI client readiness benchmark with post-ready kernel parity."""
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

ARMS = ("stock", "client", "client_native", "client_lean", "client_both")
CHILD = r'''
import os, sys, time
arm, root, bundle = sys.argv[1:]
sys.path.insert(0, os.path.join(root, "ready", "python"))
sys.path.insert(0, os.path.join(root, "client"))
if arm == "stock":
    import nytro
    def load(): return nytro.load_verified_bundle(bundle)
else:
    import nytro_client
    native = arm in ("client_native", "client_both")
    lean = arm in ("client_lean", "client_both")
    def load(): return nytro_client.load_verified_bundle(bundle, native=native, lean=lean)
t0 = time.perf_counter_ns()
module = load()
tready = time.perf_counter_ns()
import json
print(json.dumps({"event":"READY","internal_ready_ns":tready-t0,"pid":os.getpid(),
  "module_path":module.__file__,"manifest":module.__nytro_manifest__()},
  separators=(",",":")), flush=True)
literal, supplementary = module.literal, module.supplementary
cases = ((literal, [(b"hello",1),(b"",1),(b"\x00",0),(b"\x1f",0),(b" ",1),
  (b"~",1),(b"\x7f",0),(b"\x80",1),("Orca caf\xe9 \u03a9".encode(),1)]),
 (supplementary, [(b"",0),(b"\xef\xbf\xbf",0),(b"\xf0\x90\x80\x80",1),
  (b"\xf0\x9f\x98\x80"+b"a"*4095,1),(b"a"*4095+b"\xf0\x9f\x98\x80",1)]))
for fn, inputs in cases:
  for value, expected in inputs:
    if fn(value) != expected: raise RuntimeError("post-ready parity failure")
print(json.dumps({"event":"DONE","parity":True},separators=(",",":")), flush=True)
'''


def digest(roots):
    found = {}
    for root in roots:
        if root.is_file():
            paths = (root,)
        elif root.is_dir():
            paths = sorted(p for p in root.rglob("*") if p.is_file())
        else:
            continue
        for path in paths:
            found[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def q(values, p):
    values = sorted(values)
    x = (len(values) - 1) * p
    i = int(x)
    return values[i] + (x - i) * (values[min(i + 1, len(values) - 1)] - values[i])


def sample(arm, command, root, env, timeout):
    start = time.perf_counter_ns()
    proc = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, close_fds=True)
    poller = select.poll()
    poller.register(proc.stdout.fileno(), select.POLLIN | select.POLLHUP | select.POLLERR)
    end = time.monotonic() + timeout
    data = bytearray()
    try:
        while b"\n" not in data:
            remain = end - time.monotonic()
            if remain <= 0 or not poller.poll(max(1, int(remain * 1000))):
                raise TimeoutError(f"{arm} READY deadline")
            block = os.read(proc.stdout.fileno(), 4096)
            if not block:
                raise RuntimeError(f"{arm} exited before READY: {proc.stderr.read(4096)!r}")
            data.extend(block)
            if len(data) > 8192:
                raise ValueError("oversized READY record")
        ready_clock = time.perf_counter_ns()
        line, rest = bytes(data).split(b"\n", 1)
        ready = json.loads(line)
        if ready.get("event") != "READY" or type(ready.get("internal_ready_ns")) is not int:
            raise ValueError(f"bad READY result for {arm}")
        out, err = proc.communicate(timeout=max(.01, end - time.monotonic()))
        if proc.returncode:
            raise RuntimeError(f"{arm} parity/exit {proc.returncode}: {err[:4096]!r}")
        messages = [json.loads(item) for item in (rest + out).splitlines() if item]
        if messages != [{"event": "DONE", "parity": True}]:
            raise ValueError(f"{arm} parity not confirmed")
        stop = time.perf_counter_ns()
        return {"arm":arm,"pid":ready["pid"],"round":None,"position":None,
          "launch_to_ready_us":(ready_clock-start)/1000,
          "internal_verified_ready_us":ready["internal_ready_ns"]/1000,
          "process_total_to_parity_exit_us":(stop-start)/1000,
          "ready_to_parity_exit_us":(stop-ready_clock)/1000,
          "manifest":ready["manifest"],"module_path":ready["module_path"],
          "returncode":proc.returncode,"parity":True}
    except BaseException:
        if proc.poll() is None: proc.kill()
        try: proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--timeout", type=float, default=8.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = parser.parse_args()
    if sys.platform != "linux" or sys.version_info[:2] < (3,14) or args.rounds < 2:
        parser.error("requires Linux CPython 3.14+ and at least two rounds")
    root = args.root.resolve()
    bundle = root / "proof" / "receipt_scan.nytro-bundle.json"
    checker = root / "nytro-check"
    launch = root / "launcher"
    client = root / "client" / "nytro_client.py"
    for path in (bundle, checker, launch, client, root / "ready" / "python" / "nytro",
                 root / "lean" / "min_bundle.py"):
        if not path.exists(): parser.error(f"missing staged input {path}")
    script = root / ".client-cold-child.py"
    script.write_text(CHILD, encoding="utf-8")
    watched = [root / "client", root / "ready" / "python" / "nytro", root / "proof",
               checker, launch, root / "lean", script]
    before = digest(watched)
    env = {"PATH":"/usr/local/bin:/usr/bin:/bin","LANG":"C.UTF-8","LC_ALL":"C.UTF-8",
           "NYTRO_NYTRO_CHECK_BIN":str(checker.resolve())}
    rng = random.Random(args.seed)
    rows = []
    for round_no in range(1,args.rounds+1):
        order = list(args.arms)
        rng.shuffle(order)
        for position, arm in enumerate(order,1):
            command = [sys.executable,"-I","-S","-B",str(script),arm,str(root),str(bundle)]
            row = sample(arm,command,root,env,args.timeout)
            row["round"],row["position"] = round_no,position
            rows.append(row)
    after = digest(watched)
    if before != after: raise RuntimeError("benchmark input fingerprints changed")
    summary = {}
    for arm in args.arms:
        group = [row for row in rows if row["arm"] == arm]
        summary[arm] = {key:{"n":len(group),"median_us":statistics.median(r[key] for r in group),
            "p95_us":q([r[key] for r in group],.95),"max_us":max(r[key] for r in group),
            "under_1000us":sum(r[key] < 1000 for r in group)}
            for key in ("launch_to_ready_us","internal_verified_ready_us",
                        "process_total_to_parity_exit_us")}
    report = {"schema":"nytro.client-cold-start.v1","python":sys.version,
      "platform":platform.platform(),"affinity":sorted(os.sched_getaffinity(0)),
      "rounds":args.rounds,"seed":args.seed,"timeout_s":args.timeout,
      "arms":list(args.arms),"inputs_sha256":before,"summary":summary,"rows":rows,
      "clock":"parent Popen to READY, plus child first public API call to verified load",
      "safety":"fresh interpreter/checker per trial, full bundle gate, manifest and 14 parity cases"}
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
