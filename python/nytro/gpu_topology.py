"""First-principles GPU/MIG topology, memory-hierarchy & roofline planner (`nytro.gpu_topology`).

Zero-`nvcc`, zero-hard-dependency discovery via `torch.cuda` (when present) or
`libcuda.so` / `ctypes`. Exposes SM counts, L2 cache size, HBM/GDDR6 bandwidth,
hardware engines (NVDEC/NVENC/OFA/NVJPEG), MIG slice partitioning, SM-aligned
launch plans, and ML decode tok/s roofline bounds.
"""

from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class HardwareEngines:
    nvdec: int
    nvenc: int
    ofa: int
    nvjpeg: int
    mig_supported: bool
    max_mig_slices: int


@dataclass(frozen=True)
class GPUTopology:
    device_index: int
    name: str
    arch: str
    sm_major: int
    sm_minor: int
    sm_count: int
    l2_cache_bytes: int
    total_mem_bytes: int
    mem_bus_width_bits: int
    mem_clock_khz: int
    peak_bandwidth_gbs: float
    max_threads_per_sm: int
    shared_mem_per_sm: int
    shared_mem_per_block: int
    regs_per_sm: int
    mig_enabled: bool
    is_mig_instance: bool
    engines: HardwareEngines
    source: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LaunchPlan:
    n_elements: int
    working_set_bytes: int
    arithmetic_intensity: float
    l2_resident: bool
    regime: str
    block_size: int
    grid_size: int
    waves_per_sm: float
    effective_bandwidth_gbs: float
    estimated_us: float


@dataclass(frozen=True)
class ToksRoofline:
    active_params_b: float
    bytes_per_param: float
    batch_size: int
    weights_gb: float
    kv_gb: float
    total_read_gb_per_step: float
    peak_bandwidth_gbs: float
    ideal_decode_toks_per_sec: float
    practical_decode_toks_per_sec: float
    recommended_quant: str
    primary_bottleneck: str


def _infer_engines(sm_major: int, sm_minor: int, name: str) -> HardwareEngines:
    up = name.upper()
    if sm_major == 10:  # Blackwell (B200 / GB200)
        return HardwareEngines(nvdec=7, nvenc=0, ofa=1, nvjpeg=7, mig_supported=True, max_mig_slices=7)
    if sm_major == 9:  # Hopper (H100 / H200)
        return HardwareEngines(nvdec=7, nvenc=0, ofa=1, nvjpeg=7, mig_supported=True, max_mig_slices=7)
    if sm_major == 8 and sm_minor == 9:  # Ada (L40S / L4 / RTX 4090)
        if "L40" in up:
            return HardwareEngines(nvdec=3, nvenc=3, ofa=1, nvjpeg=1, mig_supported=False, max_mig_slices=1)
        if "L4" in up:
            return HardwareEngines(nvdec=4, nvenc=2, ofa=1, nvjpeg=4, mig_supported=False, max_mig_slices=1)
        return HardwareEngines(nvdec=1, nvenc=2, ofa=1, nvjpeg=1, mig_supported=False, max_mig_slices=1)
    if sm_major == 8 and sm_minor == 0:  # Ampere DC (A100)
        return HardwareEngines(nvdec=5, nvenc=0, ofa=1, nvjpeg=5, mig_supported=True, max_mig_slices=7)
    if sm_major == 8 and sm_minor == 6:  # Ampere WS/DC (A10 / A40)
        return HardwareEngines(nvdec=2, nvenc=1, ofa=1, nvjpeg=1, mig_supported=False, max_mig_slices=1)
    return HardwareEngines(nvdec=1, nvenc=1, ofa=0, nvjpeg=0, mig_supported=False, max_mig_slices=1)


def _estimate_peak_bw_gbs(mem_bus_width_bits: int, mem_clock_khz: int, name: str, sm_major: int, sm_minor: int) -> float:
    up = name.upper()
    # Known datacenter memory peaks when driver leaves clock attr at 0
    if "H200" in up:
        return 4800.0
    if "H100" in up and "PCI" in up:
        return 2000.0
    if "H100" in up:
        return 3352.0
    if "B200" in up or "GB200" in up:
        return 8000.0
    if "L40S" in up or "L40" in up:
        return 864.0
    if "A100" in up and "80" in up:
        return 2039.0
    if "A100" in up:
        return 1555.0
    if mem_bus_width_bits > 0 and mem_clock_khz > 0:
        # DDR effective rate = 2 * mem_clock_khz (kHz -> Hz = *1e3, bytes = /8, GB/s = /1e9)
        return round((mem_bus_width_bits / 8.0) * (mem_clock_khz * 2.0 * 1e3) / 1e9, 2)
    if sm_major >= 9:
        return 3000.0
    return 800.0


def _probe_libcuda(device_index: int) -> Optional[GPUTopology]:
    """Query CUDA driver directly via libcuda.so without nvcc or NVML."""
    for libname in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
        try:
            lib = ctypes.CDLL(libname)
            break
        except OSError:
            lib = None  # type: ignore[assignment]
    if lib is None:
        return None
    if lib.cuInit(0) != 0:
        return None
    dev = ctypes.c_int(0)
    if lib.cuDeviceGet(ctypes.byref(dev), device_index) != 0:
        return None
    name_buf = ctypes.create_string_buffer(256)
    lib.cuDeviceGetName(name_buf, 256, dev)
    name = name_buf.value.decode("utf-8", errors="replace").strip()

    def _attr(attr_id: int) -> int:
        val = ctypes.c_int(0)
        rc = lib.cuDeviceGetAttribute(ctypes.byref(val), attr_id, dev)
        return int(val.value) if rc == 0 else 0

    total_mem = ctypes.c_size_t(0)
    try:
        lib.cuDeviceTotalMem_v2(ctypes.byref(total_mem), dev)
    except AttributeError:
        try:
            lib.cuDeviceTotalMem(ctypes.byref(total_mem), dev)
        except Exception:
            pass

    sm_major = _attr(75)  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
    sm_minor = _attr(76)  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
    sm_count = _attr(16)  # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
    l2_bytes = _attr(38)  # CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE
    mem_clock_khz = _attr(36)  # CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE
    bus_width = _attr(37)  # CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH
    max_threads_sm = _attr(39)  # CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR
    shmem_sm = _attr(81)  # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR
    shmem_blk = _attr(8)  # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK
    regs_sm = _attr(82)  # CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR
    mig_attr = _attr(113)  # CU_DEVICE_ATTRIBUTE_MULTI_INSTANCE_GPU_MODE if exposed
    is_mig = "MIG" in name.upper() or mig_attr > 0
    engines = _infer_engines(sm_major, sm_minor, name)
    bw = _estimate_peak_bw_gbs(bus_width, mem_clock_khz, name, sm_major, sm_minor)

    return GPUTopology(
        device_index=device_index,
        name=name,
        arch=f"sm_{sm_major}{sm_minor}",
        sm_major=sm_major,
        sm_minor=sm_minor,
        sm_count=sm_count,
        l2_cache_bytes=l2_bytes,
        total_mem_bytes=int(total_mem.value),
        mem_bus_width_bits=bus_width,
        mem_clock_khz=mem_clock_khz,
        peak_bandwidth_gbs=bw,
        max_threads_per_sm=max_threads_sm,
        shared_mem_per_sm=shmem_sm,
        shared_mem_per_block=shmem_blk,
        regs_per_sm=regs_sm,
        mig_enabled=bool(mig_attr > 0 or is_mig),
        is_mig_instance=is_mig,
        engines=engines,
        source="libcuda",
    )


def probe_gpu_topology(device_index: int = 0) -> Optional[GPUTopology]:
    """Probe GPU/MIG topology via `libcuda.so` first, falling back to `torch.cuda`."""
    topo = _probe_libcuda(device_index)
    if topo is not None:
        return topo
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available() or device_index >= torch.cuda.device_count():
            return None
        p = torch.cuda.get_device_properties(device_index)
        sm_major = int(p.major)
        sm_minor = int(p.minor)
        name = str(p.name)
        engines = _infer_engines(sm_major, sm_minor, name)
        l2 = int(getattr(p, "L2_cache_size", 0))
        bw = _estimate_peak_bw_gbs(0, 0, name, sm_major, sm_minor)
        return GPUTopology(
            device_index=device_index,
            name=name,
            arch=f"sm_{sm_major}{sm_minor}",
            sm_major=sm_major,
            sm_minor=sm_minor,
            sm_count=int(p.multi_processor_count),
            l2_cache_bytes=l2,
            total_mem_bytes=int(p.total_memory),
            mem_bus_width_bits=0,
            mem_clock_khz=0,
            peak_bandwidth_gbs=bw,
            max_threads_per_sm=int(getattr(p, "max_threads_per_multi_processor", 1536)),
            shared_mem_per_sm=int(getattr(p, "shared_memory_per_multiprocessor", 102400)),
            shared_mem_per_block=int(getattr(p, "shared_memory_per_block", 49152)),
            regs_per_sm=int(getattr(p, "regs_per_multiprocessor", 65536)),
            mig_enabled="MIG" in name.upper(),
            is_mig_instance="MIG" in name.upper(),
            engines=engines,
            source="torch.cuda",
        )
    except Exception:
        return None


def recommend_launch_plan(
    topo: GPUTopology,
    *,
    n_elements: int,
    bytes_per_elem: int = 4,
    ops_per_elem: float = 2.0,
    reads_plus_writes: float = 2.0,
) -> LaunchPlan:
    """Compute an SM-wave-aligned, L2-aware launch plan from first principles."""
    n = max(1, int(n_elements))
    bpe = max(1, int(bytes_per_elem))
    working_set = int(n * bpe * reads_plus_writes)
    l2_budget = max(1, int(topo.l2_cache_bytes * 0.75)) if topo.l2_cache_bytes > 0 else 0
    l2_resident = bool(l2_budget > 0 and working_set <= l2_budget)
    ai = float(ops_per_elem) / max(1.0, float(bpe) * reads_plus_writes)

    # Choose warp-aligned block size targeting high occupancy without excess register spill
    if n < 2048:
        block_size = 128
    elif l2_resident:
        block_size = 256
    else:
        block_size = 512 if topo.sm_major >= 8 else 256

    raw_blocks = (n + block_size - 1) // block_size
    sm = max(1, topo.sm_count)
    # Wave-align grid for steady-state memory-bandwidth saturation
    if raw_blocks > sm:
        waves = max(1, (raw_blocks + sm - 1) // sm)
        grid_size = min(raw_blocks, waves * sm)
    else:
        grid_size = raw_blocks
    waves_per_sm = float(grid_size) / float(sm)

    # L2 effective bandwidth is ~2.8x-4x HBM/GDDR6 on Ampere/Ada/Hopper
    eff_bw = topo.peak_bandwidth_gbs * (2.5 if l2_resident else 0.85)
    regime = "l2_bandwidth_bound" if l2_resident else ("hbm_gddr_bandwidth_bound" if ai < 32.0 else "compute_bound")
    est_us = (working_set / max(1.0, eff_bw * 1e9)) * 1e6 + 2.5  # +2.5 us kernel launch floor
    return LaunchPlan(
        n_elements=n,
        working_set_bytes=working_set,
        arithmetic_intensity=round(ai, 4),
        l2_resident=l2_resident,
        regime=regime,
        block_size=block_size,
        grid_size=grid_size,
        waves_per_sm=round(waves_per_sm, 2),
        effective_bandwidth_gbs=round(eff_bw, 2),
        estimated_us=round(est_us, 3),
    )


def plan_mig_slices(topo: GPUTopology, *, model_mem_gb: float, max_tenants: int = 7) -> Dict[str, Any]:
    """Recommend hardware-isolated MIG slice layout for multi-tenant enterprise ML serving."""
    if not topo.engines.mig_supported:
        return {
            "mig_supported": False,
            "arch": topo.arch,
            "name": topo.name,
            "recommended_profile": "full_gpu_mps_or_cuda_streams",
            "slices": 1,
            "reason": f"{topo.name} ({topo.arch}) does not support hardware MIG; use CUDA Graph + separate streams / MPS isolation.",
        }
    total_gb = topo.total_mem_bytes / (1024.0 ** 3)
    req_gb = max(1.0, float(model_mem_gb) * 1.25)  # +25% KV/activation headroom
    if total_gb >= 70.0:
        profiles: List[Tuple[str, float, int]] = [
            ("1g.10gb", 10.0, 7),
            ("2g.20gb", 20.0, 3),
            ("3g.40gb", 40.0, 2),
            ("4g.40gb", 40.0, 1),
            ("7g.80gb", 80.0, 1),
        ]
    else:
        profiles = [
            ("1g.5gb", 5.0, 7),
            ("2g.10gb", 10.0, 3),
            ("3g.20gb", 20.0, 2),
            ("4g.20gb", 20.0, 1),
            ("7g.40gb", 40.0, 1),
        ]
    for pname, mem_gb, cap in profiles:
        if req_gb <= mem_gb:
            return {
                "mig_supported": True,
                "arch": topo.arch,
                "name": topo.name,
                "recommended_profile": pname,
                "slices": min(cap, max(1, int(max_tenants))),
                "per_slice_mem_gb": mem_gb,
                "reason": "Hardware-isolated SM + L2 + memory-controller slice prevents tail-latency noisy neighbors.",
            }
    return {
        "mig_supported": True,
        "arch": topo.arch,
        "name": topo.name,
        "recommended_profile": "tensor_parallel_multi_gpu",
        "slices": 1,
        "reason": f"Model headroom ({req_gb:.1f} GB) exceeds single GPU ({total_gb:.1f} GB); use TP with fixed-order RMSNorm.",
    }


def estimate_decode_toks_roofline(
    topo: GPUTopology,
    *,
    active_params_b: float,
    bytes_per_param: float = 0.5,
    kv_bytes_per_tok: float = 0.0,
    batch_size: int = 1,
    efficiency: float = 0.80,
) -> ToksRoofline:
    """First-principles LLM decode tokens/sec roofline (memory-bandwidth bound)."""
    weights_gb = max(0.01, float(active_params_b) * float(bytes_per_param))
    kv_gb = max(0.0, (float(kv_bytes_per_tok) * max(1, int(batch_size))) / 1e9)
    total_read_gb = weights_gb + kv_gb
    ideal_toks = (topo.peak_bandwidth_gbs / total_read_gb) * max(1, int(batch_size))
    practical_toks = ideal_toks * min(1.0, max(0.1, float(efficiency)))
    if bytes_per_param >= 1.5:
        rec_q = "FP8_E4M3FN or INT4_Q4_0/MXFP4 (2x-4x decode tok/s lift on bandwidth-bound regimes)"
    elif bytes_per_param >= 0.9:
        rec_q = "INT4_Q4_0/MXFP4 + FP8 KV-cache (cuts weight & KV traffic ~2x)"
    else:
        rec_q = "Already quantized; fuse RMSNorm/RoPE/SwiGLU + CUDA Graphs + speculative decoding"
    bottleneck = "kv_cache_bandwidth" if kv_gb > weights_gb * 0.5 else "weight_read_bandwidth"
    return ToksRoofline(
        active_params_b=float(active_params_b),
        bytes_per_param=float(bytes_per_param),
        batch_size=max(1, int(batch_size)),
        weights_gb=round(weights_gb, 3),
        kv_gb=round(kv_gb, 3),
        total_read_gb_per_step=round(total_read_gb, 3),
        peak_bandwidth_gbs=topo.peak_bandwidth_gbs,
        ideal_decode_toks_per_sec=round(ideal_toks, 1),
        practical_decode_toks_per_sec=round(practical_toks, 1),
        recommended_quant=rec_q,
        primary_bottleneck=bottleneck,
    )


@dataclass(frozen=True)
class ClusterSavingsPlan:
    target_gbps: float
    target_gbs: float
    per_gpu_effective_gbs: float
    baseline_gpus_needed: int
    optimized_gpus_needed: int
    gpus_saved: int
    hourly_cost_baseline_usd: float
    hourly_cost_optimized_usd: float
    annual_savings_usd: float
    cost_reduction_pct: float


def estimate_cluster_bandwidth_and_savings(
    topo: GPUTopology,
    *,
    target_gbps: float = 100_000.0,
    bytes_per_param_baseline: float = 2.0,
    bytes_per_param_opt: float = 0.5,
    gpu_hourly_usd: float = 1.15,
    bw_efficiency_baseline: float = 0.72,
    bw_efficiency_opt: float = 0.88,
    hours_per_year: float = 8760.0,
) -> ClusterSavingsPlan:
    """Compute exact GPU count and annual dollar savings for a target aggregate bandwidth SLA.

    Note: ``100,000 Gbps`` == ``12,500 GB/s`` (``12.5 TB/s``). Quantization + fusion
    reduces bytes read per token by ``bpp_base / bpp_opt``, multiplying effective
    token-serving bandwidth per GPU without violating silicon physics.
    """
    import math

    target_gbs = float(target_gbps) / 8.0
    per_gpu_base_gbs = max(1.0, topo.peak_bandwidth_gbs * bw_efficiency_baseline)
    quant_factor = max(1.0, float(bytes_per_param_baseline) / max(0.25, float(bytes_per_param_opt)))
    per_gpu_opt_gbs = max(1.0, topo.peak_bandwidth_gbs * bw_efficiency_opt * quant_factor)

    n_base = int(math.ceil(target_gbs / per_gpu_base_gbs))
    n_opt = int(math.ceil(target_gbs / per_gpu_opt_gbs))
    saved = max(0, n_base - n_opt)
    cost_base_hr = n_base * float(gpu_hourly_usd)
    cost_opt_hr = n_opt * float(gpu_hourly_usd)
    annual_saved = (cost_base_hr - cost_opt_hr) * float(hours_per_year)
    pct = ((cost_base_hr - cost_opt_hr) / cost_base_hr * 100.0) if cost_base_hr > 0 else 0.0
    return ClusterSavingsPlan(
        target_gbps=float(target_gbps),
        target_gbs=round(target_gbs, 1),
        per_gpu_effective_gbs=round(per_gpu_opt_gbs, 1),
        baseline_gpus_needed=n_base,
        optimized_gpus_needed=n_opt,
        gpus_saved=saved,
        hourly_cost_baseline_usd=round(cost_base_hr, 2),
        hourly_cost_optimized_usd=round(cost_opt_hr, 2),
        annual_savings_usd=round(annual_saved, 2),
        cost_reduction_pct=round(pct, 1),
    )


__all__ = [
    "ClusterSavingsPlan",
    "GPUTopology",
    "HardwareEngines",
    "LaunchPlan",
    "ToksRoofline",
    "estimate_cluster_bandwidth_and_savings",
    "estimate_decode_toks_roofline",
    "plan_mig_slices",
    "probe_gpu_topology",
    "recommend_launch_plan",
]
