"""Zero-Dependency Verified GGUF v3 Exporter & Ollama Modelfile Generator (`nytro.llm.gguf_export`).

Closes the local train -> export -> run loop with ZERO external dependencies
(pure Python stdlib + `numpy` — no `llama-cpp-python`, no `gguf`, no `safetensors`,
no `torch` import required!):

  - Exports PyTorch `nn.Module` (duck-typed, including automatic PEFT/LoRA weight
    merging `W + (alpha / r) * B @ A`), HuggingFace `.safetensors` directories,
    `.npz` checkpoints, or plain `Dict[str, np.ndarray]` state dicts into standard
    32-byte-aligned **GGUF v3** files (`Q4_0`, `Q8_0`, `F16`, `F32`).
  - Automatic HuggingFace -> GGUF tensor name mapping (`Llama`, `Qwen2/2.5/3`,
    `Mistral`, `Gemma-2/3`) + exact NeoX -> GGUF interleaved-RoPE Q/K row permutation
    for bit-exact compatibility with `nytro-serve`, `llama.cpp`, `Ollama`, and `LM Studio`.
  - Embeds Nytro cryptographic provenance metadata (`nytro.exporter_version`,
    `nytro.quantization`, optional `nytro.proof_sha256`).
  - Auto-generates ready-to-run Ollama `Modelfile` templates (`llama3`, `qwen2`,
    `mistral`, `gemma`).
  - Built-in round-trip integrity audit via `GGUFReader` (`verify=True`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

import nytro
from nytro.llm.gguf_loader import (
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q8_0,
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    GGUFReader,
    _pack_gguf_q4_0_bytes,
)

QUANT_NAME_TO_TYPE: Dict[str, int] = {
    "f32": GGML_TYPE_F32,
    "f16": GGML_TYPE_F16,
    "q8_0": GGML_TYPE_Q8_0,
    "q4_0": GGML_TYPE_Q4_0,
}

# Pure zero-dep SafeTensors dtype table
_SAFETENSORS_DTYPES: Dict[str, Any] = {
    "F32": np.float32,
    "F16": np.float16,
    "F64": np.float64,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "BF16": "bf16",
}


def _pack_gguf_q8_0_bytes(w: np.ndarray) -> bytes:
    """Pack a 2D `f32` matrix `[M, K]` (K % 32 == 0) into standard GGML `Q8_0` blocks (34 B / 32 elems)."""
    w2 = np.ascontiguousarray(w, dtype=np.float32)
    m, k = w2.shape
    if k % 32 != 0:
        raise ValueError(f"Q8_0 requires inner dim K % 32 == 0, got shape {w2.shape}")
    nb = k // 32
    blocks = w2.reshape(m * nb, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales = (amax / 127.0).astype(np.float16)
    scales_f32 = scales.astype(np.float32)
    inv_s = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)[:, None]
    qs = np.clip(np.rint(blocks * inv_s), -127, 127).astype(np.int8)
    out = np.empty((m * nb, 34), dtype=np.uint8)
    out[:, :2] = scales.view(np.uint8).reshape(m * nb, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def _quantize_tensor_bytes(arr: np.ndarray, target_quant: str, name: str) -> Tuple[int, bytes]:
    """Quantize a tensor cleanly according to GGML rules (1D norms stay F32, embeddings F16/F32)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    # 1D tensors (RMSNorm weights, biases, rope_freqs) MUST stay F32 in GGUF for precision!
    if a.ndim == 1 or name.endswith("_norm.weight") or name.endswith(".bias") or "rope_freqs" in name:
        return GGML_TYPE_F32, a.astype(np.float32).tobytes()

    if target_quant == "f32":
        return GGML_TYPE_F32, a.astype(np.float32).tobytes()
    if target_quant == "f16":
        return GGML_TYPE_F16, a.astype(np.float16).tobytes()

    # Keep token embeddings in F16 when quantizing to q4_0/q8_0 unless K is a multiple of 32
    if a.ndim != 2 or a.shape[1] % 32 != 0:
        return GGML_TYPE_F16, a.astype(np.float16).tobytes()

    if target_quant == "q4_0":
        return GGML_TYPE_Q4_0, _pack_gguf_q4_0_bytes(a)
    if target_quant == "q8_0":
        return GGML_TYPE_Q8_0, _pack_gguf_q8_0_bytes(a)
    raise ValueError(f"Unsupported quantization `{target_quant}` (expected f32, f16, q8_0, q4_0)")


def _to_numpy_f32(t: Any) -> np.ndarray:
    """Duck-typed conversion from PyTorch Tensor / MLX array / NumPy array -> float32 ndarray."""
    if isinstance(t, np.ndarray):
        return np.ascontiguousarray(t, dtype=np.float32)
    if hasattr(t, "detach"):
        t = t.detach()
    if hasattr(t, "cpu"):
        t = t.cpu()
    if hasattr(t, "float") and callable(t.float):
        try:
            t = t.float()
        except Exception:
            pass
    if hasattr(t, "numpy") and callable(t.numpy):
        return np.ascontiguousarray(t.numpy(), dtype=np.float32)
    return np.ascontiguousarray(np.asarray(t), dtype=np.float32)


def _read_safetensors_file(path: Path) -> Dict[str, np.ndarray]:
    """Zero-dependency `.safetensors` binary reader (pure stdlib + NumPy)."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file (too short): {path}")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if 8 + header_len > len(raw):
        raise ValueError(f"Corrupt safetensors header length in {path}")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_base = 8 + header_len
    tensors: Dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype_tag = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        chunk = raw[data_base + start : data_base + end]
        dt = _SAFETENSORS_DTYPES.get(dtype_tag)
        if dt is None:
            raise ValueError(f"Unsupported safetensors dtype `{dtype_tag}` for `{name}`")
        if dt == "bf16":
            u16 = np.frombuffer(chunk, dtype=np.uint16).astype(np.uint32)
            arr = (u16 << 16).view(np.float32).reshape(shape).copy()
        else:
            arr = np.frombuffer(chunk, dtype=dt).reshape(shape).astype(np.float32, copy=True)
        tensors[name] = arr
    return tensors


def _merge_lora_adapters(raw_state: Dict[str, np.ndarray], lora_alpha: Optional[float] = None) -> Tuple[Dict[str, np.ndarray], int]:
    """Automatically merge PEFT/LoRA `lora_A` + `lora_B` pairs into base weights (`W + (alpha/r) * B @ A`)."""
    merged: Dict[str, np.ndarray] = {}
    consumed: set[str] = set()
    merged_count = 0

    # Match `<prefix>.base_layer.weight` + `<prefix>.lora_A*.weight` + `<prefix>.lora_B*.weight`
    # or `<prefix>.weight` + `<prefix>.lora_A.weight` + `<prefix>.lora_B.weight`
    lora_a_pat = re.compile(r"^(.*)\.lora_A(?:\.[^.]+)?\.weight$")
    for key in list(raw_state.keys()):
        m = lora_a_pat.match(key)
        if not m:
            continue
        prefix = m.group(1)
        b_candidates = [
            k for k in raw_state.keys() if re.match(rf"^{re.escape(prefix)}\.lora_B(?:\.[^.]+)?\.weight$", k)
        ]
        if not b_candidates:
            continue
        b_key = b_candidates[0]
        base_key = f"{prefix}.base_layer.weight" if f"{prefix}.base_layer.weight" in raw_state else f"{prefix}.weight"
        if base_key not in raw_state:
            continue
        a_mat = raw_state[key].astype(np.float32)  # [r, in]
        b_mat = raw_state[b_key].astype(np.float32)  # [out, r]
        w_base = raw_state[base_key].astype(np.float32)
        rank = max(1, int(a_mat.shape[0]))
        scale = float(lora_alpha) / rank if lora_alpha is not None else 1.0
        clean_prefix = prefix[len("base_model.model.") :] if prefix.startswith("base_model.model.") else prefix
        target_name = f"{clean_prefix}.weight"
        merged[target_name] = (w_base + scale * (b_mat @ a_mat)).astype(np.float32)
        consumed.update({key, b_key, base_key})
        merged_count += 1

    for k, v in raw_state.items():
        if k in consumed:
            continue
        # Strip PEFT wrapper prefix `base_model.model.` if present
        clean_k = k[len("base_model.model.") :] if k.startswith("base_model.model.") else k
        merged[clean_k] = v

    return merged, merged_count


_HF_LAYER_MAP: Dict[str, str] = {
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_proj.bias": "attn_q.bias",
    "self_attn.k_proj.bias": "attn_k.bias",
    "self_attn.v_proj.bias": "attn_v.bias",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
}


def map_hf_name_to_gguf(name: str) -> str:
    """Map standard HuggingFace Llama/Qwen2/Mistral/Gemma tensor names to canonical GGUF names."""
    if name in ("model.embed_tokens.weight", "tok_embeddings.weight", "emb.weight"):
        return "token_embd.weight"
    if name in ("model.norm.weight", "norm.weight", "final_norm.weight"):
        return "output_norm.weight"
    if name in ("lm_head.weight", "output.weight"):
        return "output.weight"
    m = re.match(r"^(?:model\.)?layers\.(\d+)\.(.+)$", name)
    if m:
        layer_idx, rest = m.group(1), m.group(2)
        if rest in _HF_LAYER_MAP:
            return f"blk.{layer_idx}.{_HF_LAYER_MAP[rest]}"
    return name


def _neox_to_gguf_qk(w: np.ndarray, n_heads: int) -> np.ndarray:
    """Permute NeoX/HuggingFace half-split Q/K projection rows to GGUF interleaved-RoPE layout."""
    m_out, k_in = w.shape
    if n_heads < 1 or m_out % n_heads != 0:
        return w
    head_dim = m_out // n_heads
    if head_dim % 2 != 0:
        return w
    return w.reshape(n_heads, 2, head_dim // 2, k_in).transpose(0, 2, 1, 3).reshape(m_out, k_in)


def _w_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def _w_kv_str(buf: bytearray, k: str, v: str) -> None:
    _w_str(buf, k)
    buf.extend(struct.pack("<I", GGUF_TYPE_STRING))
    _w_str(buf, v)


def _w_kv_u32(buf: bytearray, k: str, v: int) -> None:
    _w_str(buf, k)
    buf.extend(struct.pack("<II", GGUF_TYPE_UINT32, int(v)))


def _w_kv_f32(buf: bytearray, k: str, v: float) -> None:
    _w_str(buf, k)
    buf.extend(struct.pack("<If", GGUF_TYPE_FLOAT32, float(v)))


def _w_kv_str_arr(buf: bytearray, k: str, vals: Sequence[str]) -> None:
    _w_str(buf, k)
    buf.extend(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(vals)))
    for s in vals:
        _w_str(buf, s)


@dataclass
class GGUFExportReport:
    out_path: str
    architecture: str
    quantization: str
    tensor_count: int
    lora_merged: int
    file_bytes: int
    sha256: str
    verified_roundtrip: bool
    modelfile_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "out_path": self.out_path,
            "architecture": self.architecture,
            "quantization": self.quantization,
            "tensor_count": self.tensor_count,
            "lora_merged": self.lora_merged,
            "file_bytes": self.file_bytes,
            "sha256": self.sha256,
            "verified_roundtrip": self.verified_roundtrip,
            "modelfile_path": self.modelfile_path,
        }


_OLLAMA_TEMPLATES: Dict[str, Tuple[str, List[str]]] = {
    "llama": (
        "{{ if .System }}<|start_header_id|>system<|end_header_id|>\n\n{{ .System }}<|eot_id|>{{ end }}"
        "<|start_header_id|>user<|end_header_id|>\n\n{{ .Prompt }}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
        ["<|eot_id|>", "<|end_of_text|>"],
    ),
    "qwen2": (
        "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}"
        "<|im_start|>user\n{{ .Prompt }}<|im_end|>\n<|im_start|>assistant\n",
        ["<|im_end|>", "<|endoftext|>"],
    ),
    "mistral": (
        "[INST] {{ if .System }}{{ .System }}\n\n{{ end }}{{ .Prompt }} [/INST]",
        ["</s>"],
    ),
    "gemma": (
        "<start_of_turn>user\n{{ if .System }}{{ .System }}\n\n{{ end }}{{ .Prompt }}<end_of_turn>\n"
        "<start_of_turn>model\n",
        ["<end_of_turn>", "<eos>"],
    ),
}


def write_ollama_modelfile(
    gguf_path: Union[str, Path],
    modelfile_path: Union[str, Path],
    *,
    architecture: str = "llama",
    system_prompt: Optional[str] = None,
    temperature: float = 0.7,
) -> Path:
    """Generate a ready-to-run Ollama `Modelfile` pointing at `gguf_path`."""
    gp = Path(gguf_path)
    mp = Path(modelfile_path)
    mp.parent.mkdir(parents=True, exist_ok=True)
    tmpl, stops = _OLLAMA_TEMPLATES.get(architecture, _OLLAMA_TEMPLATES["llama"])
    lines = [
        f"# Auto-generated by Nytro v{nytro.__version__} (`nytro export gguf`)",
        f"FROM ./{gp.name}",
        f'TEMPLATE """{tmpl}"""',
        f"PARAMETER temperature {temperature}",
    ]
    for st in stops:
        lines.append(f'PARAMETER stop "{st}"')
    if system_prompt:
        lines.append(f'SYSTEM """{system_prompt}"""')
    mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mp


def _extract_source(
    source: Union[str, Path, Mapping[str, Any], Any],
    config: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    cfg: Dict[str, Any] = dict(config or {})
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.is_dir():
            cfg_file = p / "config.json"
            if cfg_file.is_file():
                file_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                file_cfg.update(cfg)
                cfg = file_cfg
            st_files = sorted(p.glob("*.safetensors"))
            if st_files:
                state: Dict[str, np.ndarray] = {}
                for sf in st_files:
                    state.update(_read_safetensors_file(sf))
                return state, cfg
            npz_files = sorted(p.glob("*.npz"))
            if npz_files:
                data = np.load(npz_files[0])
                return {k: np.ascontiguousarray(data[k], dtype=np.float32) for k in data.files}, cfg
            raise FileNotFoundError(f"No .safetensors or .npz weights found in directory `{p}`")
        if p.suffix == ".safetensors":
            return _read_safetensors_file(p), cfg
        if p.suffix == ".npz":
            data = np.load(p)
            return {k: np.ascontiguousarray(data[k], dtype=np.float32) for k in data.files}, cfg
        raise ValueError(f"Unsupported checkpoint path `{p}` (expected dir, .safetensors, or .npz)")

    if isinstance(source, Mapping):
        return {str(k): _to_numpy_f32(v) for k, v in source.items()}, cfg

    # Duck-typed PyTorch nn.Module (`state_dict()` + optional `.config`)
    if hasattr(source, "state_dict") and callable(source.state_dict):
        sd = source.state_dict()
        if hasattr(source, "config") and source.config is not None:
            src_cfg = source.config
            if hasattr(src_cfg, "to_dict"):
                base_cfg = src_cfg.to_dict()
            elif isinstance(src_cfg, Mapping):
                base_cfg = dict(src_cfg)
            else:
                base_cfg = vars(src_cfg)
            base_cfg.update(cfg)
            cfg = base_cfg
        return {str(k): _to_numpy_f32(v) for k, v in sd.items()}, cfg

    raise TypeError(f"Unsupported export source type: {type(source).__name__}")


def export_gguf(
    source: Union[str, Path, Mapping[str, Any], Any],
    out_path: Union[str, Path],
    *,
    quant: str = "q4_0",
    architecture: Optional[str] = None,
    model_name: str = "nytro-exported-model",
    config: Optional[Mapping[str, Any]] = None,
    lora_alpha: Optional[float] = None,
    permute_qk: bool = True,
    proof_sha256: Optional[str] = None,
    vocab_tokens: Optional[Sequence[str]] = None,
    ollama_modelfile: Optional[Union[str, Path]] = None,
    verify: bool = True,
) -> GGUFExportReport:
    """Export a model / checkpoint / state dict to a 32-byte-aligned GGUF v3 file (`Q4_0`/`Q8_0`/`F16`/`F32`)."""
    q_norm = quant.lower().strip()
    if q_norm not in QUANT_NAME_TO_TYPE:
        raise ValueError(f"Unsupported quant `{quant}` (expected one of {sorted(QUANT_NAME_TO_TYPE)})")

    raw_state, cfg = _extract_source(source, config=config)
    merged_state, lora_merged = _merge_lora_adapters(raw_state, lora_alpha=lora_alpha)

    arch = (
        architecture
        or str(cfg.get("model_type") or cfg.get("architecture") or "llama").lower()
    )
    if arch.startswith("qwen"):
        arch = "qwen2"
    elif arch.startswith("gemma"):
        arch = "gemma"
    elif arch.startswith("mistral"):
        arch = "mistral"
    elif arch not in ("llama", "qwen2", "mistral", "gemma"):
        arch = "llama"

    # Map HF names -> canonical GGUF names and infer architecture dimensions
    gguf_arrays: Dict[str, np.ndarray] = {}
    for k, arr in merged_state.items():
        gguf_arrays[map_hf_name_to_gguf(k)] = arr

    layer_indices = [
        int(m.group(1))
        for k in gguf_arrays
        for m in [re.match(r"^blk\.(\d+)\.", k)]
        if m
    ]
    n_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layers") or (max(layer_indices) + 1 if layer_indices else 1))
    emb = gguf_arrays.get("token_embd.weight")
    dim = int(cfg.get("hidden_size") or cfg.get("dim") or (emb.shape[1] if emb is not None and emb.ndim == 2 else 64))
    vocab_size = int(cfg.get("vocab_size") or (emb.shape[0] if emb is not None and emb.ndim == 2 else 256))
    n_heads = int(cfg.get("num_attention_heads") or cfg.get("n_heads") or max(1, dim // 64))
    n_kv_heads = int(cfg.get("num_key_value_heads") or cfg.get("n_kv_heads") or n_heads)
    ffn_gate = gguf_arrays.get("blk.0.ffn_gate.weight")
    ffn_dim = int(
        cfg.get("intermediate_size")
        or cfg.get("hidden_dim")
        or (ffn_gate.shape[0] if ffn_gate is not None and ffn_gate.ndim == 2 else dim * 4)
    )
    rope_theta = float(cfg.get("rope_theta", 500000.0))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-5))

    # Quantize tensors (with NeoX -> GGUF Q/K permutation when requested)
    tensors_list: List[Tuple[str, Tuple[int, ...], int, bytes]] = []
    for gname in sorted(gguf_arrays.keys()):
        arr = gguf_arrays[gname]
        if permute_qk and arr.ndim == 2:
            if gname.endswith(".attn_q.weight"):
                arr = _neox_to_gguf_qk(arr, n_heads)
            elif gname.endswith(".attn_k.weight"):
                arr = _neox_to_gguf_qk(arr, n_kv_heads)
        gtype, payload = _quantize_tensor_bytes(arr, q_norm, gname)
        tensors_list.append((gname, tuple(int(d) for d in arr.shape), gtype, payload))

    # Build GGUF v3 metadata block
    align = 32
    kv_buf = bytearray()
    kv_count = 0

    def add_str(k: str, v: str) -> None:
        nonlocal kv_count
        _w_kv_str(kv_buf, k, v)
        kv_count += 1

    def add_u32(k: str, v: int) -> None:
        nonlocal kv_count
        _w_kv_u32(kv_buf, k, v)
        kv_count += 1

    def add_f32(k: str, v: float) -> None:
        nonlocal kv_count
        _w_kv_f32(kv_buf, k, v)
        kv_count += 1

    add_str("general.architecture", arch)
    add_str("general.name", model_name)
    add_u32("general.alignment", align)
    add_u32(f"{arch}.block_count", n_layers)
    add_u32(f"{arch}.embedding_length", dim)
    add_u32(f"{arch}.attention.head_count", n_heads)
    add_u32(f"{arch}.attention.head_count_kv", n_kv_heads)
    add_u32(f"{arch}.feed_forward_length", ffn_dim)
    add_f32(f"{arch}.rope.freq_base", rope_theta)
    add_f32(f"{arch}.attention.layer_norm_rms_epsilon", rms_eps)
    add_str("nytro.exporter_version", nytro.__version__)
    add_str("nytro.quantization", q_norm)
    if proof_sha256:
        add_str("nytro.proof_sha256", proof_sha256)
    if vocab_tokens is not None:
        _w_kv_str_arr(kv_buf, "tokenizer.ggml.tokens", vocab_tokens)
        kv_count += 1
        add_u32("tokenizer.ggml.bos_token_id", int(cfg.get("bos_token_id", 0)))
        add_u32("tokenizer.ggml.eos_token_id", int(cfg.get("eos_token_id", 1)))

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", 3, len(tensors_list), kv_count))
    header.extend(kv_buf)

    data_blob = bytearray()
    for name, shape, gtype, payload in tensors_list:
        rem = len(data_blob) % align
        if rem:
            data_blob.extend(b"\x00" * (align - rem))
        off = len(data_blob)
        data_blob.extend(payload)
        _w_str(header, name)
        header.extend(struct.pack("<I", len(shape)))
        for d in reversed(shape):
            header.extend(struct.pack("<Q", d))
        header.extend(struct.pack("<IQ", gtype, off))

    rem = len(header) % align
    if rem:
        header.extend(b"\x00" * (align - rem))

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    full_bytes = bytes(header) + bytes(data_blob)
    out_p.write_bytes(full_bytes)
    sha = hashlib.sha256(full_bytes).hexdigest()

    verified_rt = False
    if verify:
        reader = GGUFReader(str(out_p))
        try:
            assert reader.version == 3, f"Expected GGUF v3, got v{reader.version}"
            assert len(reader.tensors) == len(tensors_list), "Tensor count mismatch on round-trip"
            assert reader.meta.get("general.architecture") == arch
            assert reader.meta.get("nytro.exporter_version") == nytro.__version__
            for name, shape, gtype, _payload in tensors_list:
                ti = reader.tensors[name]
                assert ti.shape == shape, f"Shape mismatch for {name}: {ti.shape} vs {shape}"
                assert ti.ggml_type == gtype, f"Type mismatch for {name}: {ti.ggml_type} vs {gtype}"
            verified_rt = True
        finally:
            reader.close()

    mf_path_str: Optional[str] = None
    if ollama_modelfile is not None:
        mf_p = write_ollama_modelfile(out_p, ollama_modelfile, architecture=arch)
        mf_path_str = str(mf_p)

    return GGUFExportReport(
        out_path=str(out_p),
        architecture=arch,
        quantization=q_norm,
        tensor_count=len(tensors_list),
        lora_merged=lora_merged,
        file_bytes=len(full_bytes),
        sha256=sha,
        verified_roundtrip=verified_rt,
        modelfile_path=mf_path_str,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nytro export",
        description="Export models/checkpoints to verified GGUF v3 (+ Ollama Modelfile)",
    )
    sub = parser.add_subparsers(dest="format", required=True)
    p_gguf = sub.add_parser("gguf", help="Export to 32-byte-aligned GGUF v3 (q4_0/q8_0/f16/f32)")
    p_gguf.add_argument("source", help="Checkpoint directory (.safetensors + config.json), .safetensors, or .npz")
    p_gguf.add_argument("--out", "-o", required=True, help="Output .gguf file path")
    p_gguf.add_argument("--quant", "-q", default="q4_0", choices=sorted(QUANT_NAME_TO_TYPE), help="GGML quantization")
    p_gguf.add_argument("--arch", default=None, help="Override architecture (llama, qwen2, mistral, gemma)")
    p_gguf.add_argument("--name", default="nytro-exported-model", help="GGUF general.name metadata")
    p_gguf.add_argument("--lora-alpha", type=float, default=None, help="LoRA alpha scaling when merging adapters")
    p_gguf.add_argument("--no-permute-qk", action="store_true", help="Disable NeoX->GGUF Q/K RoPE row permutation")
    p_gguf.add_argument("--ollama-modelfile", default=None, help="Optional path to generate an Ollama Modelfile")
    p_gguf.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(list(argv) if argv is not None else sys.argv[1:])

    report = export_gguf(
        args.source,
        args.out,
        quant=args.quant,
        architecture=args.arch,
        model_name=args.name,
        lora_alpha=args.lora_alpha,
        permute_qk=not args.no_permute_qk,
        ollama_modelfile=args.ollama_modelfile,
        verify=True,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"EXPORTED GGUF v3: {report.out_path} ({report.file_bytes / 1024:.1f} KiB, "
            f"quant={report.quantization}, tensors={report.tensor_count}, "
            f"lora_merged={report.lora_merged}, sha256={report.sha256[:16]}.., "
            f"verified_roundtrip={report.verified_roundtrip})"
        )
        if report.modelfile_path:
            print(f"  Ollama Modelfile: {report.modelfile_path}")
    return 0


__all__ = [
    "GGUFExportReport",
    "QUANT_NAME_TO_TYPE",
    "export_gguf",
    "map_hf_name_to_gguf",
    "write_ollama_modelfile",
    "main",
]
