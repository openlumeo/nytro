#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
./build.sh
python3.14 - <<'PY'
import os, subprocess, signal
relay=os.path.abspath("relay")
child="import json;print(json.dumps({'event':'READY','internal_ready_ns':1,'pid':1,'module_path':'/tmp/x','manifest':{}},separators=(',',':')),flush=True);print('{\\\"event\\\":\\\"DONE\\\",\\\"parity\\\":true}',flush=True)"
p=subprocess.run([relay,"--timeout-ms","2000","--","/usr/bin/python3.14","-I","-B","-S","-c",child],capture_output=True,timeout=3)
assert p.returncode==0,(p.returncode,p.stderr)
assert p.stdout.splitlines()[0].startswith(b'{"event":"READY"'),p.stdout
assert p.stdout.splitlines()[1]==b'{"event":"DONE","parity":true}',p.stdout
assert b"NATIVE_RELAY_READY_US=" in p.stderr,p.stderr
p=subprocess.run([relay,"--timeout-ms","100","--","/usr/bin/python3.14","-I","-B","-S","-c","import time;time.sleep(5)"],capture_output=True,timeout=2)
assert p.returncode!=0 and b"deadline exceeded" in p.stderr,(p.returncode,p.stderr)
p=subprocess.run(["/usr/bin/python3.14","-c", "import signal,subprocess;signal.signal(signal.SIGCHLD,signal.SIG_IGN);p=subprocess.run([%r,'--timeout-ms','1000','--','/usr/bin/printf','x'],capture_output=True);assert b'default SIGCHLD' in p.stderr,p.stderr" % relay],capture_output=True,timeout=3)
assert p.returncode==0,p.stderr
print("PASS valid READY/DONE, dispatch telemetry, timeout/reap, SIGCHLD refusal")
PY
