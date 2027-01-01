"""Unit tests for first-principles GPU/MIG topology, roofline planning & #58 no-numpy codecs."""

from __future__ import annotations

from nytro import gpu_topology as gt


def _mock_topo(name: str, sm_major: int, sm_minor: int, sms: int, l2_mb: int, mem_gb: int, bw: float) -> gt.GPUTopology:
    return gt.GPUTopology(
        device_index=0,
        name=name,
        arch=f"sm_{sm_major}{sm_minor}",
        sm_major=sm_major,
        sm_minor=sm_minor,
        sm_count=sms,
        l2_cache_bytes=l2_mb * 1024 * 1024,
        total_mem_bytes=mem_gb * (1024 ** 3),
        mem_bus_width_bits=0,
        mem_clock_khz=0,
        peak_bandwidth_gbs=bw,
        max_threads_per_sm=2048,
        shared_mem_per_sm=228 * 1024,
        shared_mem_per_block=48 * 1024,
        regs_per_sm=65536,
        mig_enabled=False,
        is_mig_instance=False,
        engines=gt._infer_engines(sm_major, sm_minor, name),
        source="mock",
    )


def test_mig_planning_h100_vs_l40s():
    h100 = _mock_topo("NVIDIA H100 80GB HBM3", 9, 0, 132, 50, 80, 3352.0)
    plan_h100 = gt.plan_mig_slices(h100, model_mem_gb=7.5, max_tenants=7)
    assert plan_h100["mig_supported"] is True
    assert plan_h100["recommended_profile"] == "1g.10gb"
    assert plan_h100["slices"] == 7

    plan_big = gt.plan_mig_slices(h100, model_mem_gb=70.0)
    assert plan_big["recommended_profile"] == "tensor_parallel_multi_gpu"

    l40s = _mock_topo("NVIDIA L40S", 8, 9, 142, 96, 48, 864.0)
    plan_l40s = gt.plan_mig_slices(l40s, model_mem_gb=7.5)
    assert plan_l40s["mig_supported"] is False
    assert plan_l40s["slices"] == 1
    assert l40s.engines.nvdec == 3 and l40s.engines.nvenc == 3 and l40s.engines.ofa == 1


def test_launch_plan_l2_vs_hbm():
    l40s = _mock_topo("NVIDIA L40S", 8, 9, 142, 96, 48, 864.0)
    small = gt.recommend_launch_plan(l40s, n_elements=1_000_000, bytes_per_elem=4)
    assert small.l2_resident is True
    assert small.regime == "l2_bandwidth_bound"
    big = gt.recommend_launch_plan(l40s, n_elements=64_000_000, bytes_per_elem=4)
    assert big.l2_resident is False
    assert big.regime == "hbm_gddr_bandwidth_bound"


def test_toks_roofline_quant_lift():
    h100 = _mock_topo("NVIDIA H100 80GB HBM3", 9, 0, 132, 50, 80, 3352.0)
    bf16 = gt.estimate_decode_toks_roofline(h100, active_params_b=8.0, bytes_per_param=2.0, batch_size=1)
    q4 = gt.estimate_decode_toks_roofline(h100, active_params_b=8.0, bytes_per_param=0.5, batch_size=1)
    assert q4.ideal_decode_toks_per_sec > bf16.ideal_decode_toks_per_sec * 3.9


def test_cluster_100tbps_savings():
    l40s = _mock_topo("NVIDIA L40S", 8, 9, 142, 96, 48, 864.0)
    plan = gt.estimate_cluster_bandwidth_and_savings(l40s, target_gbps=100_000.0, gpu_hourly_usd=1.15)
    assert plan.target_gbs == 12500.0
    assert plan.baseline_gpus_needed == 21
    assert plan.optimized_gpus_needed == 5
    assert plan.gpus_saved == 16
    assert plan.annual_savings_usd > 150_000.0
