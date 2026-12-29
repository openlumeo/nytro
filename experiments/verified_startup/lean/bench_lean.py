"""Import-minimal startup experiment layered on the shared fresh-process harness."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
HARNESS=HERE.parent/"harness"/"bench.py"
PARENT=HERE.parent/"parent"/"bench_parent.py"
def load(path,name):
 import importlib.util
 spec=importlib.util.spec_from_file_location(name,path)
 if spec is None or spec.loader is None: raise RuntimeError(f"cannot load {path}")
 mod=importlib.util.module_from_spec(spec)
 sys.modules[spec.name]=mod
 spec.loader.exec_module(mod)
 return mod

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--root",type=Path,default=Path("."))
 p.add_argument("--rounds",type=int,default=60)
 p.add_argument("--seed",type=int,default=1)
 p.add_argument("--output",type=Path,required=True)
 p.add_argument("--arms",nargs="+",choices=("stock","slim","native","lean","lean_native"),default=["stock","slim","native","lean","lean_native"])
 p.add_argument("--relay",type=Path,nargs="?",const=HERE.parent/"parent"/"relay")
 p.add_argument("--timeout",type=float,default=8.0)
 a=p.parse_args()
 h=load(HARNESS,"nytro_lean_harness")
 parent=load(PARENT,"nytro_parent_runner")
 original=h.CHILD.replace("import importlib.util, json, os, sys, time","import json, os, sys, time")
 needle='''if mode in ("stock", "nosite"):
    import nytro
    loader = lambda: nytro.load_verified_bundle(bundle)
else:
    # Loading the module file directly avoids executing nytro/__init__.py.
    # _bundle.py has no relative imports, so its full gate stays identical.
    spec = importlib.util.spec_from_file_location("nytro_bundle_bench", os.path.join(root, "python", "nytro", "_bundle.py"))
    _bundle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_bundle)
    loader = lambda: _bundle._load(checker, bundle, 2.0)
'''
 repl='''if mode == "stock":
    import nytro
    loader = lambda: nytro.load_verified_bundle(bundle)
elif mode in ("lean", "lean_native"):
    lean_dir = os.path.join(root, "lean")
    if not os.path.isdir(lean_dir) and os.path.isdir(os.path.join(root, "..", "lean")):
        lean_dir = os.path.join(root, "..", "lean")
    sys.path.insert(0, lean_dir)
    import min_bundle as _bundle
    loader = lambda: _bundle._load(checker, bundle, 2.0)
else:
    import importlib.util
    spec = importlib.util.spec_from_file_location("nytro_bundle_bench", os.path.join(root, "python", "nytro", "_bundle.py"))
    _bundle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_bundle)
    loader = lambda: _bundle._load(checker, bundle, 2.0)
'''
 if needle not in original: raise SystemExit("harness child changed")
 child=original.replace(needle,repl)
 child=child.replace('if mode == "native":','if mode in ("native", "lean_native"):')
 child=child.replace('("stock", "nosite", "slim", "native", "embed")','("stock", "nosite", "slim", "native", "embed", "lean", "lean_native")')
 h.CHILD=child;h.DEFAULT_ARMS=tuple(a.arms)
 old_command=h.command_for
 def command_for(arm,script,root,bundle,native_dir,embed_dir):
  if arm in ("lean","lean_native"):
   return [sys.executable,"-I","-B","-S",str(script),arm,str(root),str(bundle),str(native_dir)]
  return old_command(arm,script,root,bundle,native_dir,embed_dir)
 h.command_for=command_for
 if a.relay:
  relay=a.relay.resolve()
  def run_one(arm,command,cwd,env,timeout): return parent.native_run(arm,command,cwd,env,timeout,relay)
  h.run_one=run_one
 a.root=a.root.resolve();a.output=a.output.resolve()
 stage=a.root; root=stage/"ready" if (stage/"ready"/"python"/"nytro").is_dir() else stage
 tree=root/"lean" if (root/"lean").is_dir() else stage/"lean"
 if not tree.is_dir(): raise FileNotFoundError(tree)
 before=h.digest_tree([tree])
 report=h.benchmark(a)
 after=h.digest_tree([tree])
 if before!=after: raise RuntimeError("minimal prototype changed during run")
 report["lean_prototype_sha256"]=before
 if a.relay:
  import statistics
  for arm in a.arms:
   vals=[row["native_parent_dispatch_us"] for row in report["rows"] if row["arm"]==arm]
   report["summary"][arm]["native_parent_dispatch_us"]={"n":len(vals),"median_us":statistics.median(vals),"p95_us":h.quantile(vals,.95),"max_us":max(vals),"under_1000us":sum(value<1000 for value in vals)}
  report["parent_relay"]={"path":str(relay),"sha256":hashlib.sha256(relay.read_bytes()).hexdigest()}
 a.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
 print(json.dumps(report["summary"],indent=2))
 return 0
if __name__=="__main__": raise SystemExit(main())
