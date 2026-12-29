from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
src=(root/"min_bundle.py").read_bytes()
for name in (b"importlib.util",b"import threading",b"import signal",b"import math"):
    assert name not in src,name
print("staged_sha256",hashlib.sha256(src).hexdigest())
