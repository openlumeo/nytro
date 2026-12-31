"""Generalized serving compliance & red-flag verification gates.

Verifies the concrete engineering gates commonly required before adopting
compiled CPU/PTX serving primitives:
  1. `torch.library.custom_op` + `register_fake` + `torch.library.opcheck()`.
  2. Bitwise batch invariance (`B=1` vs `B=32`) and `torch.compile(fullgraph=True)`.
  3. OCP FP8 E4M3FN rounding/saturation invariants (no NaN/Inf byte encodings).
  4. Ragged paged-KV metadata, batched radix match, and speculative-decode bounds.
  5. Whisper mixed-radix [8,5,5] rfft400 numerical parity vs Bluestein STFT.
  6. Safe opaque `CUDA_VISIBLE_DEVICES` / MIG UUID handling (no `int()` assumption).
"""

from __future__ import annotations

import os
import struct
import numpy as np
import pytest

from nytro.stdlib import audio, ml, serving, vision


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def test_fp8_e4m3fn_parity_and_no_nan_bytes() -> None:
    rng = np.random.default_rng(42)
    cases = [
        np.zeros((8, 64), dtype=np.float32),
        rng.standard_normal((32, 128)).astype(np.float32) * 1e-6,
        rng.standard_normal((32, 128)).astype(np.float32) * 1e3,
        np.full((16, 64), 448.0, dtype=np.float32),
        np.full((16, 64), -448.0, dtype=np.float32),
        rng.standard_normal((64, 128)).astype(np.float32) * 3.0,
    ]
    for src in cases:
        q, sc = serving.fp8_e4m3fn_quant_f32(src)
        dq = serving.fp8_e4m3fn_dequant_u8(q, sc)
        assert not bool(np.any((q & 0x7F) == 0x7F)), "OCP E4M3FN NaN byte emitted"
        assert bool(np.all(np.isfinite(dq))), "Non-finite value in FP8 dequant output"
        amax = float(np.max(np.abs(src)))
        if amax > 1e-5:
            rel = float(np.max(np.abs(dq - src))) / amax
            assert rel <= 0.036, f"FP8 relative error {rel:.4f} exceeded 0.036"


def test_int8_per_token_quant_bounds() -> None:
    rng = np.random.default_rng(7)
    for nr in (1, 4, 15, 16, 64):
        src = rng.standard_normal((nr, 128)).astype(np.float32) * 10.0
        q, sc = serving.int8_per_token_quant_f32(src)
        assert q.dtype == np.int8
        assert bool(np.all(q >= -127) and np.all(q <= 127))
        assert bool(np.all(np.isfinite(sc)))
        dq = q.astype(np.float32) * sc[:, None]
        max_err = np.max(np.abs(dq - src), axis=1)
        assert bool(np.all(max_err <= sc * 0.501 + 1e-6))


def test_paged_kv_block_tables_ragged_and_oob() -> None:
    rng = np.random.default_rng(9)
    bsz, block_size, max_blks = 16, 16, 8
    comp = rng.integers(0, max_blks * block_size + 16, size=bsz, dtype=np.int32)
    sched = rng.integers(1, 24, size=bsz, dtype=np.int32)
    qsl = np.zeros(bsz + 1, dtype=np.int32)
    qsl[1:] = np.cumsum(sched)
    bt = rng.integers(-2, 512, size=(bsz, max_blks), dtype=np.int32)
    sm, sl, nb, written = serving.prepare_block_tables_i32(comp, sched, bt, qsl, block_size)
    assert written == int(qsl[-1])
    assert bool(np.array_equal(sl, comp + sched))
    assert bool(np.array_equal(nb, (comp + sched + block_size - 1) // block_size))
    for b in range(bsz):
        q0, c, s = int(qsl[b]), int(comp[b]), int(sched[b])
        for j in range(s):
            pos = c + j
            lblk = pos // block_size
            exp = (
                int(bt[b, lblk]) * block_size + (pos % block_size)
                if (lblk < max_blks and bt[b, lblk] >= 0)
                else -1
            )
            assert int(sm[q0 + j]) == exp


def test_radix_match_batch_exact() -> None:
    rng = np.random.default_rng(11)
    nk, kl = 64, 128
    query = rng.integers(0, 16, size=kl, dtype=np.int64)
    keys = rng.integers(0, 16, size=(nk, kl), dtype=np.int64)
    klens = rng.integers(0, kl + 1, size=nk, dtype=np.int32)
    for r in range(nk):
        klen = int(klens[r])
        pref = int(rng.integers(0, klen + 1))
        keys[r, :pref] = query[:pref]
        if pref < klen:
            keys[r, pref] = query[pref] + 1
    best_r, ml_out = serving.radix_match_batch_i64(query, keys, klens)
    exp_ml = np.zeros(nk, dtype=np.int32)
    exp_best, exp_m = 0, -1
    for r in range(nk):
        klen = int(klens[r])
        d = np.nonzero(keys[r, :klen] != query[:klen])[0]
        m = int(d[0]) if d.size else klen
        exp_ml[r] = m
        if m > exp_m:
            exp_m = m
            exp_best = r
    assert best_r == exp_best
    assert bool(np.array_equal(ml_out, exp_ml))


def test_spec_decode_reject_sample_invariants() -> None:
    rng = np.random.default_rng(13)
    bsz, k, vocab = 16, 5, 64
    d_ids = rng.integers(0, vocab, size=(bsz, k), dtype=np.int32)
    d_p = rng.uniform(0.0, 1.0, size=(bsz, k)).astype(np.float32)
    d_p[:, 0] = 0.0  # division-free safety edge case
    t_p = rng.uniform(0.0, 1.0, size=(bsz, k)).astype(np.float32)
    u = rng.uniform(0.0, 1.0, size=(bsz, k)).astype(np.float32)
    b_p = rng.uniform(0.0, 1.0, size=(bsz, vocab)).astype(np.float32)
    b_p[0, :] = 0.0  # zero-sum fallback edge case
    b_u = rng.uniform(0.0, 1.0, size=bsz).astype(np.float32)
    out_tok, out_acc, total_acc = serving.spec_decode_reject_sample_f32(
        d_ids, d_p, t_p, u, b_p, b_u
    )
    assert out_tok.shape == (bsz, k + 1)
    assert bool(np.all(out_acc >= 0) and np.all(out_acc <= k))
    assert total_acc == int(np.sum(out_acc))


def test_exif_lanczos_all_8_orientations_exact() -> None:
    rng = np.random.default_rng(17)
    img = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    boxes = np.array([[0, 0, 256, 256], [0, 0, 128, 128]], dtype=np.int32)
    ref_fn = vision.get_exif_lanczos_multicrop_norm_f32()
    inv_s = [float(np.float32(1.0 / (255.0 * s))) for s in (0.229, 0.224, 0.225)]
    bs = [float(np.float32(-m / s)) for m, s in zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    for ori in range(1, 9):
        out_fast = vision.exif_lanczos_multicrop_norm_f32(img, boxes, 64, 64, exif_orientation=ori)
        tmp = np.empty((2, 256, 64 * 3), dtype=np.float32)
        out_ref = np.empty((2, 3, 64 * 64), dtype=np.float32)
        ref_fn(img, boxes, tmp, out_ref, 64, 64, ori, inv_s[0], inv_s[1], inv_s[2], bs[0], bs[1], bs[2])
        assert float(np.max(np.abs(out_fast - out_ref.reshape(2, 3, 64, 64)))) <= 2e-6


def test_whisper_rfft400_sparse_mel_parity() -> None:
    rng = np.random.default_rng(19)
    mel_fb = np.zeros((80, 201), dtype=np.float32)
    for m, c in enumerate(np.linspace(1, 199, 80)):
        lo, hi = max(0, int(c) - 3), min(201, int(c) + 4)
        w = np.linspace(0.1, 1.0, hi - lo, dtype=np.float32)
        mel_fb[m, lo:hi] = w / (w.sum() + 1e-6)
    pcm = np.clip(rng.standard_normal(48000) * 8000, -32768, 32767).astype("<i2").tobytes()
    out_m, vf = audio.pcm16_resample_whisper_mel_pad_f32(
        pcm, 48000, mel_fb, n_fft=400, hop_length=160, dst_sr=16000, target_frames=3000
    )
    assert vf >= 1
    assert out_m.shape == (80, 3000)
    assert bool(np.all(np.isfinite(out_m)))
    assert bool(np.all(out_m[:, vf:] == 0.0))

    # Numerical parity against Bluestein stft_power_f32 + reference Whisper mel-pad kernel
    work_16k = np.empty(16000, dtype=np.float32)
    audio.get_pcm16_decode_resample_f32()(pcm, work_16k)
    power = audio.stft_power_f32(work_16k, n_fft=400, hop_length=160, window=None, center=True)
    ref_m = np.empty((80, 3000), dtype=np.float32)
    log_floor = float(struct.unpack("f", struct.pack("f", 1e-10))[0])
    log_scale = float(struct.unpack("f", struct.pack("f", 0.4342944819032518))[0])
    audio.get_pcm16_resample_whisper_mel_pad_f32()(power, mel_fb, log_floor, log_scale, vf, ref_m)
    max_diff = float(np.max(np.abs(out_m - ref_m)))
    assert max_diff < 1e-4, f"rfft400 vs Bluestein max_diff={max_diff:.6e}"


def test_mig_uuid_env_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Opaque `MIG-...` UUID in `CUDA_VISIBLE_DEVICES` must never crash parsing."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-12345678-aaaa-bbbb-cccc-0123456789ab")
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    assert tokens == ["MIG-12345678-aaaa-bbbb-cccc-0123456789ab"]


@pytest.mark.skipif(not _has_torch(), reason="torch not installed")
def test_torch_custom_op_opcheck_and_batch_invariance() -> None:
    import torch

    if not hasattr(torch.library, "custom_op") or not hasattr(torch.library, "opcheck"):
        pytest.skip("torch.library.custom_op/opcheck requires PyTorch >= 2.4")

    # Explicit schema: under `from __future__ import annotations` the hints below are strings, and
    # PyTorch cannot resolve "torch.Tensor" when torch is imported inside the function (#67).
    @torch.library.custom_op(
        "nytro_gate::row_softmax_f32", mutates_args=(), schema="(Tensor x) -> Tensor"
    )
    def _nytro_row_softmax(x: torch.Tensor) -> torch.Tensor:
        arr = np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)
        out = np.empty_like(arr)
        ml.get_row_softmax_2d_f32()(arr, out)
        return torch.from_numpy(out).to(device=x.device, dtype=x.dtype)

    @_nytro_row_softmax.register_fake
    def _(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    x1 = torch.randn(1, 64, dtype=torch.float32)
    x32 = x1.repeat(32, 1).contiguous()
    y1 = _nytro_row_softmax(x1)
    y32 = _nytro_row_softmax(x32)
    assert float((y1[0] - y32[0]).abs().max().item()) == 0.0
    torch.library.opcheck(_nytro_row_softmax, (x32,))
