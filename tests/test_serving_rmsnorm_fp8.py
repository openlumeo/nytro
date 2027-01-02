"""Tests for ServingRMSNormFP8Hook fallback contract."""

from nytro.serving_rmsnorm_fp8 import ServingRMSNormFP8Hook


def test_serving_hook_fallback_stats() -> None:
    class DummyNorm:
        weight = None

        def __call__(self, x):
            return x * 2

    hook = ServingRMSNormFP8Hook(DummyNorm(), eps=1e-6)
    assert hook(7) == 14
    assert hook.stats() == {"fused_calls": 0, "fallback_calls": 1}
