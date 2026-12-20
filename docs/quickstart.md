# PyRattle Quickstart (`v1.0.0`)

PyRattle compiles a statically verified `@verified` Python subset through frozen `PyVIR` into bounds-elided, data-race-free native CPU (`C11`/LLVM or `Rust`), Apple Silicon Metal GPU (`--backend metal`), and dynamic NVIDIA PTX (`--backend cuda`) CPython `abi3` extensions — each cryptographically bound to a `.pyrcert` certificate independently audited by `pyrattle-check`.

## 1. Install (Zero `rustc` Required on End-User Machines)

```bash
pip install dist/pyrattle-1.0.0-*.whl
```

Only a C compiler (`clang`/`cc`) and `numpy` are needed at runtime.

## 2. Write & Run a `@verified` Kernel

```python
import numpy as np
from pyrattle import MutSlice, Slice, f32, i64, prange, requires, sqrt, verified

@verified(backend="c")
def rmsnorm_f32(x: Slice[f32], w: Slice[f32], out: MutSlice[f32], eps: f32) -> i64:
    requires(len(x) >= 1)
    requires(len(w) == len(x))
    requires(len(out) == len(x))
    requires(eps > 0.0)
    n: i64 = len(x)
    s: f32 = f32(0.0)
    for i in range(0, n):
        s = s + x[i] * x[i]
    inv: f32 = f32(1.0) / sqrt(s / f32(n) + eps)
    for i in prange(0, n):
        out[i] = x[i] * inv * w[i]
    return n
```

## 3. CLI Commands

```bash
# Verify & emit .pyvir, .pyrcert, and SMT-LIB 2.6 .smt2
pyrattle verify examples/ml_kernels.py --out-dir build

# Build native CPython abi3 extension (--backend c|rust|metal|cuda)
pyrattle build examples/ml_llama3_verified.py --out-dir build --backend metal

# Independently audit certificate (+ optional live Z3 SMT replay)
pyrattle-check build/ml_llama3_verified.pyrcert --pyvir build/ml_llama3_verified.pyvir --smt build/ml_llama3_verified.smt2

# Serve any Llama-3 / Qwen2.5 / Mistral GGUF over OpenAI-compatible HTTP with proof headers
pyrattle-serve path/to/model.gguf --port 8080
```
