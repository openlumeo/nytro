import pytest

from nytro import fused_rmsnorm_fp8 as fn


def test_import_is_lazy():
    assert callable(fn.rmsnorm_fp8_quant)
    assert callable(fn.rmsnorm_fp8_reference)
    assert isinstance(fn.is_triton_fp8_available(), bool)


def _has_cuda_fp8():
    return fn.is_triton_fp8_available()


@pytest.mark.skipif(not _has_cuda_fp8(), reason="requires CUDA sm_89+ with torch.float8_e4m3fn and triton")
@pytest.mark.parametrize("shape", [(128, 4096), (256, 3072), (64, 5120)])
def test_fused_parity_and_non_pow2(shape):
    import torch

    torch.manual_seed(0)
    rows, cols = shape
    x = torch.randn((rows, cols), dtype=torch.bfloat16, device="cuda:0")
    w = torch.randn((cols,), dtype=torch.bfloat16, device="cuda:0")

    y_ref, s_ref = fn.rmsnorm_fp8_reference(x, w)
    y_fus, s_fus = fn.rmsnorm_fp8_quant(x, w)

    exact = float((y_ref.view(torch.uint8) == y_fus.view(torch.uint8)).float().mean().item())
    assert exact >= 0.985, f"exact FP8 match too low: {exact:.4f}"
    assert float((s_ref - s_fus).abs().max().item()) <= 1e-6
    deq_r = y_ref.float() * s_ref[:, None]
    deq_f = y_fus.float() * s_fus[:, None]
    cos = float(torch.nn.functional.cosine_similarity(deq_r.flatten(), deq_f.flatten(), dim=0).item())
    assert cos >= 0.9999


@pytest.mark.skipif(not _has_cuda_fp8(), reason="requires CUDA sm_89+ with torch.float8_e4m3fn and triton")
def test_adversarial_and_fallback():
    import torch

    w = torch.ones((4096,), dtype=torch.bfloat16, device="cuda:0")
    for x in [
        torch.zeros((16, 4096), dtype=torch.bfloat16, device="cuda:0"),
        torch.full((16, 4096), 1e-4, dtype=torch.bfloat16, device="cuda:0"),
        torch.randn((16, 4096), dtype=torch.bfloat16, device="cuda:0") * 1e3,
        -torch.rand((16, 4096), dtype=torch.bfloat16, device="cuda:0") - 0.1,
    ]:
        y, s = fn.rmsnorm_fp8_quant(x, w)
        assert torch.isfinite(s).all()
        assert torch.isfinite(y.float()).all()

    # Non-contiguous last dim falls back cleanly
    x_nc = torch.randn((32, 256), dtype=torch.bfloat16, device="cuda:0").t()
    w_nc = torch.ones((32,), dtype=torch.bfloat16, device="cuda:0")
    y_nc, s_nc = fn.rmsnorm_fp8_quant(x_nc, w_nc)
    assert y_nc.shape == x_nc.shape
    assert s_nc.shape == (x_nc.shape[0],)


@pytest.mark.skipif(not _has_cuda_fp8(), reason="requires CUDA sm_89+ with torch.float8_e4m3fn and triton")
def test_cuda_graph_capture_and_replay():
    import torch

    rows, cols = 2048, 4096
    x = torch.randn((rows, cols), dtype=torch.bfloat16, device="cuda:0")
    w = torch.randn((cols,), dtype=torch.bfloat16, device="cuda:0")
    y_out = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device="cuda:0")
    s_out = torch.empty((rows,), dtype=torch.float32, device="cuda:0")

    for _ in range(3):
        fn.rmsnorm_fp8_quant(x, w, out=y_out, scale_out=s_out)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn.rmsnorm_fp8_quant(x, w, out=y_out, scale_out=s_out)
    g.replay()
    torch.cuda.synchronize()

    y_ref, s_ref = fn.rmsnorm_fp8_reference(x, w)
    exact = float((y_ref.view(torch.uint8) == y_out.view(torch.uint8)).float().mean().item())
    assert exact >= 0.985
    assert float((s_ref - s_out).abs().max().item()) <= 1e-6


@pytest.mark.skipif(not _has_cuda_fp8(), reason="requires CUDA sm_89+ with torch.float8_e4m3fn and triton")
def test_add_rmsnorm_and_swiglu_fp8_parity():
    import torch

    torch.manual_seed(7)
    x = torch.randn((128, 3584), dtype=torch.bfloat16, device="cuda:0")
    r = torch.randn((128, 3584), dtype=torch.bfloat16, device="cuda:0")
    w = torch.randn((3584,), dtype=torch.bfloat16, device="cuda:0")
    hr, yr, sr = fn.add_rmsnorm_fp8_reference(x, r, w)
    hf, yf, sf = fn.add_rmsnorm_fp8_quant(x, r, w)
    assert torch.equal(hr, hf)
    assert float((yr.view(torch.uint8) == yf.view(torch.uint8)).float().mean().item()) >= 0.97
    assert float((sr - sf).abs().max().item()) <= 1e-3

    g = torch.randn((128, 14336), dtype=torch.bfloat16, device="cuda:0")
    u = torch.randn((128, 14336), dtype=torch.bfloat16, device="cuda:0")
    ysr, ssr = fn.swiglu_fp8_reference(g, u)
    ysf, ssf = fn.swiglu_fp8_quant(g, u)
    assert float((ysr.view(torch.uint8) == ysf.view(torch.uint8)).float().mean().item()) >= 0.99
    assert float((ssr - ssf).abs().max().item()) <= 1e-6
