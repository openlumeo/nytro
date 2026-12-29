#!/usr/bin/env python3
"""Run the existing fresh verified-readiness harness through a native posix_spawn relay."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, re, select, statistics, subprocess, sys, time
from pathlib import Path

def load_harness(path: Path):
    spec=importlib.util.spec_from_file_location("nytro_startup_bench",path)
    if spec is None or spec.loader is None: raise RuntimeError("cannot load startup harness")
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);return mod

def native_run(arm, command, cwd, env, timeout, relay):
    wrapped=[str(relay),"--timeout-ms",str(max(1,int(timeout*1000))),"--",*command]
    start=time.perf_counter_ns()
    proc=subprocess.Popen(wrapped,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0,close_fds=True)
    assert proc.stdout is not None and proc.stderr is not None
    sel=select.poll();sel.register(proc.stdout.fileno(),select.POLLIN|select.POLLHUP|select.POLLERR)
    deadline=time.monotonic()+timeout+2.0;buf=bytearray()
    try:
        while b"\n" not in buf:
            remaining=deadline-time.monotonic()
            if remaining<=0 or not sel.poll(max(1,int(remaining*1000))): raise TimeoutError(f"{arm} READY relay deadline")
            chunk=os.read(proc.stdout.fileno(),4096)
            if not chunk: raise RuntimeError(f"{arm} relay ended early: {proc.stderr.read(8192)!r}")
            buf.extend(chunk)
            if len(buf)>8192: raise ValueError("oversized READY protocol")
        t_ready=time.perf_counter_ns();line,rest=bytes(buf).split(b"\n",1);ready=json.loads(line)
        if ready.get("event")!="READY" or not isinstance(ready.get("internal_ready_ns"),int): raise ValueError(f"bad READY {ready!r}")
        tail,err=proc.communicate(timeout=max(0.01,deadline-time.monotonic()))
        if proc.returncode: raise RuntimeError(f"native relay failed ({proc.returncode}): {err[:4096]!r}")
        messages=[json.loads(x) for x in (rest+tail).splitlines() if x]
        if messages != [{"event":"DONE","parity":True}]: raise ValueError(f"bad post-ready result {messages!r}")
        match=re.search(rb"^NATIVE_RELAY_READY_US=([0-9]+(?:\.[0-9]+)?)$",err,re.M)
        if match is None: raise ValueError(f"native dispatch timing absent: {err[:4096]!r}")
        return {"arm":arm,"pid":ready["pid"],"launch_to_ready_us":(t_ready-start)/1000,"native_parent_dispatch_us":float(match.group(1)),"internal_verified_ready_us":ready["internal_ready_ns"]/1000,"process_total_to_parity_exit_us":(time.perf_counter_ns()-start)/1000,"ready_to_parity_exit_us":(time.perf_counter_ns()-t_ready)/1000,"manifest":ready["manifest"],"parity":True,"returncode":proc.returncode}
    except BaseException:
        if proc.poll() is None: proc.kill()
        try: proc.communicate(timeout=2)
        except subprocess.TimeoutExpired: proc.kill();proc.wait()
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--harness",type=Path,required=True);p.add_argument("--relay",type=Path,required=True)
    p.add_argument("--rounds",type=int,default=60);p.add_argument("--seed",type=int,default=1);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--arms",nargs="+",default=["stock","nosite","slim"]);p.add_argument("--timeout",type=float,default=8.0)
    a=p.parse_args();h=load_harness(a.harness);relay=a.relay.resolve()
    h.run_one=lambda arm,command,cwd,env,timeout:native_run(arm,command,cwd,env,timeout,relay)
    a.root=a.root.resolve();a.output=a.output.resolve();report=h.benchmark(a)
    for arm in a.arms:
        vals=[r["native_parent_dispatch_us"] for r in report["rows"] if r["arm"]==arm]
        report["summary"][arm]["native_parent_dispatch_us"]={"n":len(vals),"median_us":statistics.median(vals),"p95_us":h.quantile(vals,.95),"max_us":max(vals),"under_1000us":sum(x<1000 for x in vals)}
    report["native_parent"]={"path":str(relay),"sha256":hashlib.sha256(relay.read_bytes()).hexdigest(),"deadline":"relay deadline is configured timeout; Python outer deadline adds two seconds for cleanup","measurement":"launch_to_ready includes native relay startup; native_parent_dispatch_us starts inside relay before pipe setup and posix_spawn"}
    a.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8");print(json.dumps(report["summary"],indent=2));return 0
if __name__=="__main__":raise SystemExit(main())
