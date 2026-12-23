<h1 align="center"><a href="https://nytro.openlumeo.com/"><img src="assets/nytro/nytro-banner.svg" width="100%" alt="Nytro by OpenLumeo · Verified native kernels for Python"></a></h1>

<p align="center">
  <a href="https://discord.gg/tBz9fPC3V"><img src="https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white" alt="Join the Discord server"></a>
  <a href="mailto:info@openlumeo.com"><img src="https://img.shields.io/badge/Email-info%40openlumeo.com-EA4335?logo=gmail&logoColor=white" alt="Email info@openlumeo.com"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/nytro/"><img src="https://img.shields.io/pypi/v/nytro?label=pypi" alt="PyPI version"></a>
  <a href="https://pypi.org/project/nytro/"><img src="https://img.shields.io/pypi/pyversions/nytro" alt="Supported Python versions"></a>
  <a href="https://github.com/openlumeo/nytro/actions/workflows/integrations.yml"><img src="https://img.shields.io/github/actions/workflow/status/openlumeo/nytro/integrations.yml?branch=main&label=integrations" alt="Integration tests"></a>
  <a href="#license"><img src="https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue" alt="License: Apache-2.0 OR MIT"></a>
  <a href="https://github.com/openlumeo/nytro/tree/main/docs"><img src="https://img.shields.io/badge/docs-read-0b7285?logo=readthedocs&logoColor=white" alt="Documentation"></a>
  <a href="https://nytro.openlumeo.com/"><img src="https://img.shields.io/badge/website-nytro.openlumeo.com-118d4f?logo=googlechrome&logoColor=white" alt="Nytro website"></a>
</p>

<p align="center">
  <a href="https://nytro.openlumeo.com/research/nytro-paper"><img src="https://img.shields.io/badge/Read%20the%20research%20paper-Nytro%20paper-0e6a47?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Read the Nytro research paper"></a>
</p>

<p align="center">
  <a href="https://nytro.openlumeo.com/">Website</a> ·
  <a href="https://nytro.openlumeo.com/research/nytro-001">Research paper</a> ·
  <a href="#download">Download</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="https://github.com/openlumeo/nytro/releases">Releases</a>
</p>

## Install with pip

```bash
pip install nytro
```

**Nytro compiles typed Python functions to native code.** Put `@verified` on a function, declare what its inputs must satisfy, and keep the rest of your application in ordinary Python. It targets C11, Rust, Metal and experimental CUDA.

- **Bad inputs stop early.** A failed length check raises before the loop writes anything.
- **The proof can be audited.** The compiler emits a certificate that a separate tool, `nytro-check`, checks.
- **Start small.** The core example needs only Python’s standard library, Nytro and a C compiler.

## Research paper

<a href="https://nytro.openlumeo.com/research/nytro-001"><img src="assets/nytro/research-paper.svg" width="100%" alt="Research paper Nytro 001: No Proof, No Binary. By Arpan Mondal, OpenLumeo."></a>

The research behind Nytro is available at **[nytro.openlumeo.com/research/nytro-001](https://nytro.openlumeo.com/research/nytro-001)**.

**[Nytro: A Proof-Carrying, Zero-Dependency Native Python Compiler with Minimal Trusted Verification Across CPU, Metal, and Zero-SDK CUDA PTX](https://nytro.openlumeo.com/research/nytro-001)**, by Arpan Mondal (OpenLumeo).

It covers:

- **The proof rules.** 22 safety rules for memory bounds, integer overflow, floating point, termination, races and constant-time code.
- **The trusted checker.** `nytro-check` audits each certificate independently of the compiler, before the binary is loaded.
- **The measurements.** Live results on Apple M3 Pro and NVIDIA A100, with the paper's stated limitations.

## Download

Nytro 3.0.0 for **CPython 3.9+**. Compiling your own kernels also needs a C11 compiler (Clang or GCC).

<table>
  <tr>
    <td><b>Platform</b></td>
    <td><b>Link</b></td>
  </tr>
  <tr>
    <td><b>macOS (Apple Silicon)</b></td>
    <td><a href="https://github.com/openlumeo/nytro/releases/download/v3.0.0/nytro-3.0.0-py3-none-macosx_11_0_arm64.whl">Download</a></td>
  </tr>
  <tr>
    <td><b>Linux (x86_64)</b></td>
    <td><a href="https://github.com/openlumeo/nytro/releases/download/v3.0.0/nytro-3.0.0-py3-none-manylinux_2_28_x86_64.whl">Download</a></td>
  </tr>
  <tr>
    <td><b>Linux (ARM64)</b></td>
    <td><a href="https://github.com/openlumeo/nytro/releases/download/v3.0.0/nytro-3.0.0-py3-none-manylinux_2_28_aarch64.whl">Download</a></td>
  </tr>
  <tr>
    <td><b>Source</b></td>
    <td><a href="https://github.com/openlumeo/nytro/releases/download/v3.0.0/nytro-3.0.0.tar.gz">Download</a></td>
  </tr>
</table>

### Install

On macOS, Linux and WSL, use the [pip install command](#install-with-pip) at the top.

#### Windows:
There is no native Windows wheel yet. Install WSL, then run the pip commands inside it.
```powershell
wsl --install -d Ubuntu
```
Inside Ubuntu, install the tools once.
```bash
sudo apt update && sudo apt install -y python3-venv gcc
```

If pip cannot find a matching wheel, [build from source](#build-from-source). See the [installation guide](https://github.com/openlumeo/nytro/blob/main/docs/quickstart.md) for platform setup.

### Extra tools

<table>
  <tr>
    <td><b>Tool</b></td>
    <td><b>Link</b></td>
  </tr>
  <tr>
    <td><b>nytro-check for macOS (Apple Silicon)</b></td>
    <td><a href="https://github.com/openlumeo/nytro/releases/download/v3.0.0/nytro-check-3.0.0-darwin-arm64.tar.gz">Download</a></td>
  </tr>
  <tr>
    <td><b>nytro-check for Linux (x86_64)</b></td>
    <td><a href="https://github.com/openlumeo/nytro/releases/download/v3.0.0/nytro-check-3.0.0-linux-x86_64.tar.gz">Download</a></td>
  </tr>
  <tr>
    <td><b>nytro-check for Linux (ARM64)</b></td>
    <td><a href="https://github.com/openlumeo/nytro/releases/download/v3.0.0/nytro-check-3.0.0-linux-aarch64.tar.gz">Download</a></td>
  </tr>
  <tr>
    <td><b>VS Code extension</b></td>
    <td><a href="https://github.com/openlumeo/nytro/releases/download/v3.0.0/nytro-vscode-3.0.0.vsix">Download</a></td>
  </tr>
  <tr>
    <td><b>Checksums (SHA-256)</b></td>
    <td><a href="https://github.com/openlumeo/nytro/releases/download/v3.0.0/SHA256SUMS.txt">Download</a></td>
  </tr>
</table>

All files are on [GitHub Releases](https://github.com/openlumeo/nytro/releases/tag/v3.0.0).

## See it in action

The [scale example](#compile-a-function) doubles three numbers. Give it three output slots and the loop can write every result. Give it two and the length check stops the call before the first write.

<img src="assets/nytro/contract.svg" width="100%" alt="Scaling 1, −2 and 3.5 gives 2, −4 and 7. A two-element output fails the contract and stays unchanged.">

## Choose a starting point

| I want to… | Start here |
|---|---|
| Compile a function without installing a tensor framework | [First kernel](#quickstart) |
| Compare a neural network layer with PyTorch | [Forward and backward check](#compare-a-pytorch-layer) |
| Parse bytes or process compressed input | [Backend and codec guide](https://github.com/openlumeo/nytro/blob/main/docs/cookbook_security.md) |
| Calculate a fixed-point VWAP or work with order books | [Finance guide](https://github.com/openlumeo/nytro/blob/main/docs/cookbook_quant.md) |
| Process nullable Arrow columns | [Data guide](https://github.com/openlumeo/nytro/blob/main/docs/cookbook_data.md) |
| Run a local GGUF model | [Local inference](#serve-a-local-model) |
| Review a certificate in CI | [Proof review](#check-the-proof) |

## Quickstart

[Install Nytro](#download) first. The core example uses only Python’s standard library and Nytro.

### Compile a function

Save this as `scale.py`. Each iteration owns one output element. The length contract makes it possible to check the read and write together.

```python
from array import array
from nytro import MutSlice, Slice, f32, i64, prange, requires, verified


@verified(backend="c")
def scale(x: Slice[f32], out: MutSlice[f32], factor: f32) -> i64:
    requires(len(x) >= 1)
    requires(len(out) == len(x))
    n: i64 = len(x)
    for i in prange(0, n):
        out[i] = x[i] * factor
    return n


if __name__ == "__main__":
    x = array("f", [1.0, -2.0, 3.5])
    out = array("f", [0.0]) * len(x)
    count = scale(x, out, 2.0)
    assert count == 3 and out.tolist() == [2.0, -4.0, 7.0]
    print(out.tolist())
```

```bash
python scale.py
```

Expected output

```text
[2.0, -4.0, 7.0]
```

**Try a failing input.** Change the output allocation to `array("f", [0.0]) * 2` and run the file again. The call should fail the length requirement before the loop writes to the buffer. Restore the original allocation to continue.

### Check the proof

Run these commands in the directory containing `scale.py`.

```bash
nytro verify scale.py --out-dir build
nytro-check build/scale.pyrcert --pyvir build/scale.pyvir
nytro build scale.py --backend c --out-dir build
```

Keep the certificate and the matching intermediate program together. A reviewer can check that pair independently. If the check fails, inspect the failed condition before changing a contract.

## What verification covers

| Stage | What it checks | Where the guarantee ends |
|---|---|---|
| Python boundary | Input contracts, compatible buffers and conflicting borrows | The surrounding Python program remains trusted code. |
| Frozen intermediate program (`PyVIR`) | Applicable rules for indexing, arithmetic, termination and parallel writes | Results depend on the declared assumptions and the rules applied to that kernel. |
| Independent checker | Certificate evidence against the matching PyVIR program | A certificate alone does not establish native machine-code equivalence. |
| Native execution | Differential tests across backends and optional C11 translation checks | Check numerical tolerances, gradients and performance on your target device. |

A proof that a softmax kernel stays in bounds cannot tell you whether your classifier picked the right label. Keep a reference implementation and evaluate the results that matter to your application.

[Verification model](https://github.com/openlumeo/nytro/blob/main/docs/verification_model.md) · [API reference](https://github.com/openlumeo/nytro/blob/main/docs/api_reference.md) · [Security policy](https://github.com/openlumeo/nytro/blob/main/SECURITY.md)

## Examples

### Compare a PyTorch layer

Install the PyTorch integration in the same environment.

```bash
python -m pip install "nytro[torch]==3.0.0"
```

Nytro’s `VerifiedGELU` uses the tanh approximation. Compare it with the same PyTorch variant before replacing a layer.

```python
import torch
from nytro.torch_nn import VerifiedGELU

x = torch.linspace(-4, 4, 257, dtype=torch.float32, requires_grad=True)
reference = torch.nn.GELU(approximate="tanh")(x)
candidate = VerifiedGELU(backend="c")(x)

torch.testing.assert_close(candidate, reference, rtol=1e-4, atol=1e-5)
grad_ref, = torch.autograd.grad(reference.sum(), x)
grad_new, = torch.autograd.grad(candidate.sum(), x)
torch.testing.assert_close(grad_new, grad_ref, rtol=1e-4, atol=1e-5)
```

These tolerances are starting points for the example. Repeat the comparison with your actual shapes, dtypes and inputs. Time the full training step before replacing more operators.

[ML cookbook](https://github.com/openlumeo/nytro/blob/main/docs/cookbook_ml.md) · [PyTorch integration](https://github.com/openlumeo/nytro/blob/main/docs/pytorch_and_llm.md) · [Layer implementations](https://github.com/openlumeo/nytro/blob/main/python/nytro/torch_nn.py)

### Serve a local model

Supply a compatible GGUF checkpoint you already have. Replace the example path and start with one slot on the loopback interface.

```bash
python -m pip install "nytro[llm]==3.0.0"
nytro-serve ./Llama-3.2-1B-Instruct-Q4_0.gguf \
  --host 127.0.0.1 --port 8080 --backend auto \
  --slots 1 --max-seq-len 2048
```

From a second terminal, send a short request.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Llama-3.2-1B-Instruct-Q4_0.gguf","messages":[{"role":"user","content":"Explain a cache in one sentence."}],"max_tokens":48,"temperature":0}'
```

**Before increasing concurrency**

- Budget for the formatted prompt plus the requested output. The standard streaming path can discard the beginning of an oversized prompt.
- Each additional slot reserves its own key and value buffers. Measure peak memory with the context length you plan to serve.
- Inspect the loaded tensor formats. The GGUF loader can repack projections at a different precision from the source file.
- Treat the HTTP server, tokenizer and scheduler as separate application code outside the kernel certificate.

[Serving guide](https://github.com/openlumeo/nytro/blob/main/docs/pytorch_and_llm.md) · [Server options](https://github.com/openlumeo/nytro/blob/main/python/nytro/serve.py) · [GGUF loader](https://github.com/openlumeo/nytro/blob/main/python/nytro/llm/gguf_loader.py)

## Choose a backend

| Target | Select | What to check |
|---|---|---|
| CPU | `c` | Start here for a portable reference run. Check that Clang or GCC is on your path. |
| Rust | `rust` | Install the Rust toolchain for Rust code generation. |
| Apple Silicon GPU | `metal` | Check Metal availability and the actual dispatch path for your dtype. |
| NVIDIA GPU | `cuda` | Experimental PTX backend. Confirm driver visibility, kernel support and CPU fallbacks. |

Backend names refer to compiler targets. Individual integrations expose a subset. Run `nytro doctor` first and check the command’s `--help` for valid choices.

## Benchmarks

The [Apple M3 Pro run](https://github.com/openlumeo/nytro/blob/main/benchmarks/baselines/m3_pro_v270_baseline.json) records Nytro **2.6.0**, revision `850dfa6`, using Metal with Q4_0 checkpoints and Q6_K output heads. The figures below are historical decode measurements. Batch columns show total tokens per second across all sequences.

<img src="assets/nytro/decode.svg" width="100%" alt="Aggregate decode throughput on Apple M3 Pro across batches of 1, 4 and 8. Exact values follow.">

| Model | Batch 1 | Batch 4 | Batch 8 | Per user at batch 8 |
|---|---:|---:|---:|---:|
| Llama-3.2 1B Instruct | 124.71 | 277.02 | 418.91 | 52.36 |
| Llama-3.1 8B Instruct | 25.61 | 57.20 | 97.17 | 12.15 |

Batching increased total throughput on this run. For the 8B model, an individual user received 25.61 tokens/s alone and 12.15 tokens/s in a batch of eight.

To compare CPU operators from a source checkout with the PyTorch extra installed, run

```bash
python scripts/bench_compare_engines.py --ops-only --backend c
```

Record the revision, device, dtype, input shape, batch size, warm-up and fallback count. Report compilation time separately from steady-state execution. For language models, separate prompt processing from decoding.

[Benchmark methodology](https://github.com/openlumeo/nytro/blob/main/docs/benchmarks.md) · [NVIDIA L4 record](https://github.com/openlumeo/nytro/blob/main/benchmarks/baselines/nvidia_l4_v300_baseline.json) · [All baseline files](https://github.com/openlumeo/nytro/tree/main/benchmarks/baselines)

## Troubleshooting

| Symptom | First check |
|---|---|
| No compatible wheel | Check the Python version and platform, then build from source if needed. |
| Compiler unavailable | Run `nytro doctor` and check `cc --version`. On macOS, install the Xcode Command Line Tools. |
| A function fails verification | Reduce it to the smallest failing loop. Check lengths, offsets, divisors and parallel writes. |
| A buffer is rejected | Check dtype, contiguity and overlap. Retry with a separate output allocation. |
| Results differ from PyTorch | Match the approximation, precision and layout. Compare forward values and gradients separately. |
| Generation ends after one token | Check how many context positions remain after chat formatting. |
| A GPU run looks slow | Confirm the selected backend and inspect fallback counts before timing again. |

## Build from source

Use Git, CPython, Rust 1.88+ with Cargo and a C11 compiler. Run the following in a fresh shell on macOS or Linux.

```bash
git clone https://github.com/openlumeo/nytro.git
cd nytro
python3 -m venv .venv
source .venv/bin/activate
python scripts/build_wheel.py --portable
python -m pip install dist/nytro-*.whl
nytro doctor
```

### Repository map

| Path | Responsibility |
|---|---|
| [python/nytro](https://github.com/openlumeo/nytro/tree/main/python/nytro) | Python types, decorators, integrations and model serving |
| [crates/nytro-cli](https://github.com/openlumeo/nytro/tree/main/crates/nytro-cli) | Compilation, verification and code generation |
| [crates/nytro-checker](https://github.com/openlumeo/nytro/tree/main/crates/nytro-checker) | Independent certificate checking |
| [crates/nytro-runtime](https://github.com/openlumeo/nytro/tree/main/crates/nytro-runtime) | Runtime and buffer ownership checks |
| [examples](https://github.com/openlumeo/nytro/tree/main/examples) | Standalone kernels and application examples |
| [benchmarks](https://github.com/openlumeo/nytro/tree/main/benchmarks) | Correctness tests, performance comparisons and recorded results |
| [scripts](https://github.com/openlumeo/nytro/tree/main/scripts) | Builds, release checks and continuous integration |

## Contributing

A useful first contribution is a small function that reproduces a mismatch. Include the expected result, the actual result, the backend and the output of `nytro doctor`. For performance changes, include the reference workload and timings from the same machine.

From the repository root, check documentation and run the project suite.

```bash
python scripts/sync_docs_numbers.py --check
python scripts/run_ci.py
```

Read the [contribution guide](https://github.com/openlumeo/nytro/blob/main/CONTRIBUTING.md) before changing proof rules. Report suspected vulnerabilities privately using the [security policy](https://github.com/openlumeo/nytro/blob/main/SECURITY.md).

[Open an issue](https://github.com/openlumeo/nytro/issues/new) · [Editor and CI setup](https://github.com/openlumeo/nytro/blob/main/docs/ide_and_ci.md) · [Changelog](https://github.com/openlumeo/nytro/blob/main/CHANGELOG.md) · [Project requirements](https://github.com/openlumeo/nytro/blob/main/PRD.md)

## License

Nytro is available under your choice of the [Apache License 2.0](https://github.com/openlumeo/nytro/blob/main/LICENSE-APACHE) or the [MIT License](https://github.com/openlumeo/nytro/blob/main/LICENSE-MIT).

## More from OpenLumeo

| [![India Gate, New Delhi](assets/nytro/open-books.svg)](https://books.openlumeo.com/) | [![Gateway of India, Mumbai](assets/nytro/office.svg)](https://openlumeo.com/blogs/introducing-lumeo-office) | [![Virupaksha gopuram, Hampi](assets/nytro/folio.svg)](https://openlumeo.com/blogs/folio-1-nano) |
|---|---|---|
| **[Open Books](https://books.openlumeo.com/)** | **[Lumeo Office](https://openlumeo.com/blogs/introducing-lumeo-office)** | **[Folio 1 Nano](https://openlumeo.com/blogs/folio-1-nano)** |
| Check financial files against their totals. | Work with documents, spreadsheets and slides. | Classify tax documents locally. |
| [Docs](https://books.openlumeo.com/docs) · [GitHub](https://github.com/openlumeo/OpenBooks) | [Word](https://github.com/openlumeo/lumeo-docx) · [Excel](https://github.com/openlumeo/lumeo-xlsx) · [PowerPoint](https://github.com/openlumeo/lumeo-pptx) | [Hugging Face](https://huggingface.co/open-lumeo/folio-1-nano) · [GitHub](https://github.com/openlumeo/folio-1-nano) |

---

<p align="center"><a href="https://openlumeo.com/"><strong>OpenLumeo</strong></a> · <a href="https://openlumeo.com/research">Research</a> · <a href="https://openlumeo.com/products">Products</a> · <a href="https://openlumeo.com/blogs">Writing</a> · <a href="https://github.com/openlumeo">GitHub</a></p>
