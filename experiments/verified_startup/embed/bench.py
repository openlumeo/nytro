#!/usr/bin/env python3
import csv
import random
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent
fastpy = root / "fastpy"
script = root / "ready.py"
python = Path("/usr/bin/python3.14")
if not fastpy.is_file() or not script.is_file():
    raise SystemExit("build fastpy and place ready.py before the run")
arms = {
    "embedded": [str(fastpy), str(script)],
    "python_isolated": [str(python), "-I", "-B", "-S", str(script)],
    "printf": ["/usr/bin/printf", "READY\\n"],
}
rows = []
rng = random.Random(20270101)
for round_id in range(1, 61):
    order = list(arms)
    rng.shuffle(order)
    for position, arm in enumerate(order, 1):
        start = time.perf_counter_ns()
        proc = subprocess.run(arms[arm], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
                              close_fds=True, timeout=5, check=False)
        elapsed = (time.perf_counter_ns() - start) / 1000
        if proc.returncode != 0 or proc.stdout != b"READY\n":
            raise RuntimeError((round_id, arm, proc.returncode, proc.stdout, proc.stderr))
        rows.append((round_id, position, arm, elapsed))
        print(f"{round_id},{position},{arm},{elapsed:.3f}", flush=True)
with (root / "native-startup.csv").open("w", newline="", encoding="ascii") as stream:
    writer = csv.writer(stream)
    writer.writerow(("round", "position", "arm", "parent_dispatch_ready_us"))
    writer.writerows(rows)
for arm in arms:
    values = sorted(row[3] for row in rows if row[2] == arm)
    quantile = lambda p: values[(len(values) - 1) * p]
    # Interpolate linear quantiles, identical to (n - 1) * p.
    def linear(p):
        k = (len(values) - 1) * p
        i = int(k)
        return values[i] + (k - i) * (values[min(i + 1, len(values) - 1)] - values[i])
    print(f"{arm}: n={len(values)} median_us={linear(.5):.3f} p95_us={linear(.95):.3f} max_us={values[-1]:.3f}")
