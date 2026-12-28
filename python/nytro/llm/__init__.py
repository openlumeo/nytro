"""Standalone Formally-Verified LLM Inference, GGUF Loader & QLoRA Subpackage (`nytro.llm`).

Works 100% standalone from an installed `nytro` wheel (`pip install nytro`) with zero
external dependencies beyond NumPy:
  - `build_verified_llm_kernels(backend="auto")` — compiles (once, cached in Proof-CAS) and
    independently audits the 20-kernel verified LLM `.abi3.so` via `nytro-check`.
  - `load_verified_gguf(gguf_path, ...)` — loads real Meta Llama-3 / 3.1 / 3.2, Qwen2.5, or
    Mistral GGUF v2/v3 checkpoints (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `F16`, `F32`) directly into
    verified GPU-pinned buffers.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import importlib.util
import os
import platform
import subprocess
import sysconfig
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import nytro

_LAZY_EXPORTS: Dict[str, str] = {
    "ARCH_REGISTRY": "nytro.llm.arch",
    "ArchSpec": "nytro.llm.arch",
    "resolve_arch_spec": "nytro.llm.arch",
    "GGML_TYPE_F16": "nytro.llm.gguf_loader",
    "GGML_TYPE_F32": "nytro.llm.gguf_loader",
    "GGML_TYPE_Q4_0": "nytro.llm.gguf_loader",
    "GGML_TYPE_Q4_1": "nytro.llm.gguf_loader",
    "GGML_TYPE_Q4_K": "nytro.llm.gguf_loader",
    "GGML_TYPE_Q6_K": "nytro.llm.gguf_loader",
    "GGML_TYPE_Q8_0": "nytro.llm.gguf_loader",
    "GGUFReader": "nytro.llm.gguf_loader",
    "GGUFTokenizer": "nytro.llm.gguf_loader",
    "LazyGGUFEmbedding": "nytro.llm.gguf_loader",
    "convert_tensor_to_nytro_q4_0": "nytro.llm.gguf_loader",
    "convert_tensor_to_nytro_q4_k": "nytro.llm.gguf_loader",
    "convert_tensor_to_nytro_q6_k": "nytro.llm.gguf_loader",
    "convert_tensor_to_nytro_q8_0": "nytro.llm.gguf_loader",
    "dequant_ggml_rows": "nytro.llm.gguf_loader",
    "load_verified_llama3_from_gguf": "nytro.llm.gguf_loader",
    "repack_gguf_q4_0_to_nytro": "nytro.llm.gguf_loader",
    "write_synthetic_llama3_gguf": "nytro.llm.gguf_loader",
    "GGUFExportReport": "nytro.llm.gguf_export",
    "export_gguf": "nytro.llm.gguf_export",
    "write_ollama_modelfile": "nytro.llm.gguf_export",
    "SpeculativeStats": "nytro.llm.speculative",
    "VerifiedSpeculativeDecoder": "nytro.llm.speculative",
    "LLaMA3Config": "nytro.llm.verified_llama",
    "VerifiedLLaMA3Model": "nytro.llm.verified_llama",
    "VerifiedQLoRALinear": "nytro.llm.verified_llama",
    "VerifiedQLoRATransformer": "nytro.llm.verified_llama",
    "dequant_q4_0_ref": "nytro.llm.verified_llama",
    "dequant_q4_k_ref": "nytro.llm.verified_llama",
    "dequant_q6_k_ref": "nytro.llm.verified_llama",
    "dequant_q8_0_ref": "nytro.llm.verified_llama",
    "pack_q4_0": "nytro.llm.verified_llama",
    "pack_q4_k": "nytro.llm.verified_llama",
    "pack_q6_k": "nytro.llm.verified_llama",
    "pack_q8_0": "nytro.llm.verified_llama",
    "precompute_rope_freqs": "nytro.llm.verified_llama",
    "sample_next_token": "nytro.llm.verified_llama",
}


def __getattr__(name: str) -> Any:
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def locate_llm_kernels_source() -> Path:
    """Locate `ml_llama3_verified.py` (bundled in installed wheel OR repo `examples/`)."""
    packaged = Path(__file__).resolve().parent / "ml_llama3_verified.py"
    if packaged.is_file():
        return packaged
    repo_ex = Path(__file__).resolve().parent.parent.parent.parent / "examples" / "ml_llama3_verified.py"
    if repo_ex.is_file():
        return repo_ex
    raise FileNotFoundError(
        "Could not locate `ml_llama3_verified.py` inside `nytro.llm` or repository `examples/`."
    )


def _has_cuda_driver() -> bool:
    """Probe `libcuda.so.1` via ctypes (`cuInit` + `cuDeviceGet`) with zero external deps."""
    import ctypes

    cands = []
    env_lib = os.environ.get("NYTRO_CUDA_LIB", "").strip()
    if env_lib:
        cands.append(env_lib)
    cands.extend(["libcuda.so.1", "libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"])
    for cand in cands:
        try:
            lib = ctypes.CDLL(cand)
            if lib.cuInit(0) != 0:
                continue
            dev = ctypes.c_int(0)
            if lib.cuDeviceGet(ctypes.byref(dev), 0) == 0:
                return True
        except Exception:
            continue
    return False


def build_verified_llm_kernels(
    backend: Optional[str] = None,
    *,
    cache_dir: Optional[str] = None,
) -> Tuple[Any, str, str, Dict[str, Any]]:
    """Build (or load cached) verified LLM `.abi3.so` and audit it with `nytro-check`.

    Returns `(mod, cert_path, pyvir_path, proof_meta)`.
    """
    if backend is None or backend == "auto":
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            be = "metal"
        elif _has_cuda_driver():
            be = "cuda"
        else:
            be = "c"
    else:
        be = backend
    src_path = locate_llm_kernels_source()
    src_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]

    base = Path(cache_dir or os.environ.get("NYTRO_CACHE_DIR", str(Path.home() / ".cache" / "nytro")))
    out_dir = base / "llm" / f"{nytro.__version__}_{src_hash}" / be
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(out_dir, 0o700)
    except OSError:
        pass

    so_path = out_dir / "ml_llama3_verified.abi3.so"
    so_sha_path = out_dir / "ml_llama3_verified.abi3.so.sha256"
    cert_path = out_dir / "ml_llama3_verified.pyrcert"
    pyvir_path = out_dir / "ml_llama3_verified.pyvir"

    cache_hit = so_path.is_file() and so_sha_path.is_file() and cert_path.is_file() and pyvir_path.is_file()
    if not cache_hit:
        cli = nytro._bin_path("nytro")
        rt = nytro._runtime_lib_path()
        cmd = [cli, "build", str(src_path), "--out-dir", str(out_dir), "--backend", be, "--runtime-lib", rt]
        py_inc = sysconfig.get_path("include") or ""
        if py_inc and os.path.isfile(os.path.join(py_inc, "Python.h")):
            cmd.extend(["--python-include", py_inc])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to build verified LLM kernels ({be}):\n{proc.stdout}\n{proc.stderr}")

    # 1. No-Proof-No-Run: audit `.pyrcert` via independent `nytro-check` BEFORE dlopen!
    import hmac
    checker = nytro._bin_path("nytro-check")
    chk = subprocess.run(
        [checker, str(cert_path), "--pyvir", str(pyvir_path)],
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0 or "VERIFIED OK" not in chk.stdout or "witnesses_bound=true" not in chk.stdout:
        raise RuntimeError(
            f"No-Proof-No-Serve: `nytro-check` rejected `ml_llama3_verified` before dlopen:\n{chk.stdout}\n{chk.stderr}"
        )

    # 2. Verify `.abi3.so` SHA-256 integrity sidecar BEFORE dlopen!
    actual_so_sha = hashlib.sha256(so_path.read_bytes()).hexdigest()
    if cache_hit:
        if not so_sha_path.is_file():
            raise RuntimeError(f"No-Proof-No-Serve: missing binary integrity sidecar `{so_sha_path}`")
        expected_so_sha = so_sha_path.read_text(encoding="utf-8").strip()
        if not hmac.compare_digest(expected_so_sha, actual_so_sha):
            raise RuntimeError(
                "No-Proof-No-Serve: cached `ml_llama3_verified.abi3.so` SHA-256 mismatch (possible cache tampering)"
            )
    else:
        tmp_sha = out_dir / f"ml_llama3_verified.abi3.so.sha256.tmp.{os.getpid()}"
        tmp_sha.write_text(actual_so_sha + "\n", encoding="utf-8")
        os.replace(tmp_sha, so_sha_path)

    loader = importlib.machinery.ExtensionFileLoader("ml_llama3_verified", str(so_path))
    spec = importlib.util.spec_from_loader("ml_llama3_verified", loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)

    from nytro.serve import audit_proof_certificate

    proof_meta = audit_proof_certificate(str(cert_path), str(pyvir_path), mod)
    return mod, str(cert_path), str(pyvir_path), proof_meta


def load_verified_gguf(
    gguf_path: str,
    *,
    backend: Optional[str] = None,
    max_seq_len: int = 512,
    lm_head_quant: str = "auto",
    auto_pin: Optional[bool] = None,
    verbose: bool = True,
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """One-call standalone loader: builds/audits verified kernels & loads a GGUF checkpoint.

    When `auto_pin` is `None` (default), CUDA backends automatically pin read-only weights
    and device-resident KV/scratch buffers via `model.pinned_gpu()` (keeping the context alive
    on `model._auto_pin_stack`; call `model.unpin_gpu()` to release).
    """
    from nytro.llm.gguf_loader import load_verified_llama3_from_gguf

    mod, _cert, _pyvir, proof_meta = build_verified_llm_kernels(backend=backend)
    model, tok, reader = load_verified_llama3_from_gguf(
        gguf_path, mod, max_seq_len=max_seq_len, lm_head_quant=lm_head_quant, verbose=verbose
    )
    should_pin = auto_pin if auto_pin is not None else (
        hasattr(mod, "__nytro_cuda_pin__") and hasattr(model, "pinned_gpu")
        and getattr(model, "_is_cuda_mod", lambda: False)()
    )
    if should_pin and hasattr(model, "pinned_gpu"):
        stack = model.pinned_gpu()
        stack.__enter__()
        model._auto_pin_stack = stack

        def _unpin_gpu() -> None:
            st = getattr(model, "_auto_pin_stack", None)
            if st is not None:
                model._auto_pin_stack = None
                st.__exit__(None, None, None)

        model.unpin_gpu = _unpin_gpu
    return model, tok, reader, proof_meta


__all__ = [
    "LLaMA3Config",
    "VerifiedLLaMA3Model",
    "VerifiedQLoRALinear",
    "VerifiedQLoRATransformer",
    "VerifiedSpeculativeDecoder",
    "SpeculativeStats",
    "GGUFReader",
    "GGUFTokenizer",
    "LazyGGUFEmbedding",
    "GGML_TYPE_F32",
    "GGML_TYPE_F16",
    "GGML_TYPE_Q4_0",
    "GGML_TYPE_Q4_1",
    "GGML_TYPE_Q8_0",
    "GGML_TYPE_Q4_K",
    "GGML_TYPE_Q6_K",
    "pack_q4_0",
    "dequant_q4_0_ref",
    "pack_q8_0",
    "dequant_q8_0_ref",
    "pack_q4_k",
    "dequant_q4_k_ref",
    "pack_q6_k",
    "dequant_q6_k_ref",
    "precompute_rope_freqs",
    "sample_next_token",
    "dequant_ggml_rows",
    "repack_gguf_q4_0_to_nytro",
    "convert_tensor_to_nytro_q4_0",
    "convert_tensor_to_nytro_q8_0",
    "convert_tensor_to_nytro_q4_k",
    "convert_tensor_to_nytro_q6_k",
    "load_verified_llama3_from_gguf",
    "write_synthetic_llama3_gguf",
    "locate_llm_kernels_source",
    "build_verified_llm_kernels",
    "load_verified_gguf",
    "export_gguf",
    "write_ollama_modelfile",
    "GGUFExportReport",
]
