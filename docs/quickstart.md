# Installation & Quickstart (`v3.0.0`)

PyRattle ships as a self-contained **`~2.32 MiB` wheel** with **zero external Python or Rust runtime dependencies**. Only a standard system C compiler (`clang` or `gcc`) is needed when compiling new `@verified` kernels on the fly.

---

## 1. Install by Platform & Hardware

### macOS (Apple Silicon M1 / M2 / M3 / M4 — CPU + Metal GPU)

```bash
# Ensure Xcode Command Line Tools (clang + Metal frameworks) are present
xcode-select --install 2>/dev/null || true

# Core verified compiler + pyrattle-check TCB + LSP + MCP (zero external deps)
pip install pyrattle

# Optional: Z3 for independent external SMT-LIB 2.6 replay (`--smt`)
brew install z3

# Verify installation & live compile+check self-test
pyrattle doctor
```

- **Backends available out of the box:** `c` (NEON-vectorized + multi-core `prange`), `metal` (Apple Silicon GPU, zero extra installs).

---

### Linux (`x86_64` & `aarch64` — `manylinux_2_28` CPU)

```bash
# Ensure gcc or clang is available (Debian/Ubuntu example)
sudo apt-get update && sudo apt-get install -y gcc z3

# Install PyRattle wheel (Python 3.9 – 3.14, incl. free-threaded 3.13t/3.14t)
pip install pyrattle
pyrattle doctor
```

---

### Linux with NVIDIA GPU (A100 `sm_80`, L4 `sm_89`, H100 `sm_90` — Zero CUDA SDK!)

PyRattle’s `--backend cuda` emits strict 7-bit ASCII **PTX 8.0 (`sm_80`)** and dynamically loads the host driver (`libcuda.so.1`) via `dlopen` — **you do NOT need `nvcc`, CUDA Toolkit headers, or PyTorch installed**:

```bash
# Verify the NVIDIA driver is visible
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv

# Install PyRattle (zero CUDA SDK required)
pip install pyrattle
pyrattle doctor
```

> **Compute Capability Note:** PTX 8.0 `.target sm_80` runs natively on **Ampere (A100, RTX 30xx/40xx)**, **Ada Lovelace (L4, L40S)**, and **Hopper (H100)** (`compute_cap >= 8.0`). On hosts without an NVIDIA GPU, `--backend cuda` builds cleanly and runs verified C11 CPU fallback with explicit fallback telemetry (`cpu_fallbacks`).

---

### Windows (`win_amd64` / `win_arm64`)

```powershell
# Ensure Visual Studio Build Tools or clang is on PATH
pip install pyrattle
pyrattle doctor
```

---

### Optional Extras & Satellite Packages

Keep the core zero-dependency, and install only the ecosystem integrations you use:

| Need | Install Command |
|---|---|
| Local GGUF LLM serving (`pyrattle-serve`, `pyrattle.llm`) & Quant/NumPy stdlib | `pip install 'pyrattle[llm]'` *(or `pip install numpy`)* |
| Drop-in PyTorch layers (`pyrattle.torch_nn`, `patch_huggingface`) | `pip install 'pyrattle[torch]'` |
| Arrow / Polars / DuckDB `@verified_udf` | `pip install 'pyrattle[arrow]'` |
| vLLM out-of-tree CPU custom-op plugin | `pip install pyrattle-vllm` |
| LangChain "No-Proof-No-Tool" wrapper | `pip install langchain-pyrattle` |
| Standalone auditor binary (no Python needed) | Download `pyrattle-check-3.0.0-<os>-<arch>.tar.gz` from GitHub Releases |
| VS Code / Cursor live diagnostics & 1-click Quick Fix | `code --install-extension pyrattle-vscode-3.0.0.vsix` |

---

### Build from Source (Git / `sdist`)

Requires Rust `1.88+` (`cargo`) and a C11 compiler (`clang`/`gcc`):

```bash
git clone https://github.com/pyrattle/pyrattle.git
cd pyrattle
cargo build --release --locked --workspace
pip install --no-build-isolation -e .
pyrattle doctor
```

---

## 2. Your First `@verified` Kernel (Zero External Libraries)

Works with Python’s built-in `array` module (or `numpy.ndarray` / `memoryview`):

```python
import array
from pyrattle import MutSlice, Slice, f32, i64, prange, requires, sqrt, verified

@verified(backend="c")
def rmsnorm_f32(x: Slice[f32], w: Slice[f32], out: MutSlice[f32], eps: f32) -> i64:
    requires(len(x) >= 1)
    requires(len(w) == len(x))
    requires(len(out) == len(x))
    requires(eps > f32(0.0))
    n: i64 = len(x)
    s: f32 = f32(0.0)
    for i in range(0, n):
        s = s + x[i] * x[i]
    inv: f32 = f32(1.0) / sqrt(s / f32(n) + eps)
    for i in prange(0, n):
        out[i] = x[i] * inv * w[i]
    return n

x = array.array("f", [1.0, 2.0, 3.0, 4.0])
w = array.array("f", [1.0, 1.0, 1.0, 1.0])
out = array.array("f", [0.0, 0.0, 0.0, 0.0])
rmsnorm_f32(x, w, out, 1e-5)
print([round(v, 4) for v in out])
```

Behind the scenes, PyRattle:
1. Lowers the function to canonical frozen `PyVIR`.
2. Proves bounds, division safety, `sqrt` domain, and `prange` race freedom (`PAR_RACE_FREE`).
3. Independently audits the `.pyrcert` certificate with `pyrattle-check` (`witnesses_bound=true`).
4. Compiles & caches a CPython `abi3` `.abi3.so` bound to `.abi3.so.sha256` and verifies the digest before `dlopen`.

---

## 3. Essential CLI Commands

```bash
# 1. Verify & emit .pyvir, .pyrcert, and SMT-LIB 2.6 .smt2
pyrattle verify examples/verified_quant_suite.py --out-dir build

# 2. Build native CPython abi3 extension (--backend c|rust|metal|cuda, optional --strict-fp)
pyrattle build examples/verified_quant_suite.py --out-dir build --backend c --strict-fp

# 3. Independently audit certificate + live Z3 SMT replay
pyrattle-check build/verified_quant_suite.pyrcert \
  --pyvir build/verified_quant_suite.pyvir \
  --smt build/verified_quant_suite.smt2 \
  --require-external

# 4. Generate a 1-command SR 11-7 / MiFID II Compliance Audit Dossier (Markdown or JSON)
pyrattle audit-report build/verified_quant_suite --smt --strict-fp --format md --out dossier.md

# 5. Diagnose & auto-repair a failing kernel using Z3 concrete counterexamples
pyrattle fix broken_kernel.py           # preview diff (safe default)
pyrattle fix broken_kernel.py --apply   # apply verified fix

# 6. Serve any Llama-3 / Qwen2.5 / Mistral GGUF over OpenAI-compatible HTTP
pyrattle-serve path/to/model.gguf --port 8080 --backend auto
```

---

## Next Steps — Jump to Your Persona Guide

- **Quant & FinTech:** [Quant & FinTech Cookbook](cookbook_quant.md)
- **ML / PyTorch / LLMs:** [ML, PyTorch & LLM Cookbook](cookbook_ml.md)
- **Backend & Security:** [Backend & Security Codecs Cookbook](cookbook_security.md)
- **Data / Arrow / Polars / DuckDB:** [Data, Arrow, Polars & DuckDB Cookbook](cookbook_data.md)
- **IDE, AI Agents & CI:** [IDE (LSP), AI Agents & CI Guide](ide_and_ci.md)
- **All Head-to-Head Numbers:** [Reproducible Benchmarks](benchmarks.md)
