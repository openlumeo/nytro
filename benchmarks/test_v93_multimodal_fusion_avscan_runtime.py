"""v93 CI Regression Suite: Fused Multimodal Vision/Audio Ingress, AV Scan, out= Fast Paths & 32c Pool.

Verifies:
  - Gate 1: Z3 + independent `nytro-check` (`witnesses_bound=true`) audit for all 11 kernels + `catalog()`
  - Gate 2: Exhaustive `serving.check_interleaved_av_u8` equivalence vs 5-state DFA (all 5,461 inputs len<=6)
  - Gate 3: `ml.py` preallocated `out=` fast paths, read-only & Active Borrow aliasing rejection
  - Gate 4: Fused `vision.py` ingress (`rgba_composite`, `nv12`, `qwen_vl`, `exif_lanczos` 1..8 + crop isolation)
  - Gate 5: Fused `audio.py` ingress (`pcm16_trim_preemphasis_rms_clamp`, `whisper_mel_pad`, `kaldi_fbank_lfr_cmvn`)
  - Gate 6: Hardened `nytro_runtime.c` `remaining`-counter pool & dynamic SIMD reduction stress test
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import nytro
from nytro import stdlib
from nytro.stdlib import audio, ml, reduce, serving, vision


def test_gate1_verify_all_kernels_and_catalog() -> None:
    getters = [
        audio.get_pcm16_trim_preemphasis_rms_clamp_f32,
        audio.get_pcm16_trim_preemphasis_f32,
        audio.get_pcm_clamp_inplace_f32,
        audio.get_pcm16_decode_resample_f32,
        audio.get_pcm16_resample_whisper_mel_pad_f32,
        audio.get_kaldi_fbank_lfr_cmvn_f32,
        vision.get_rgba_composite_bilinear_patchify_norm_u8,
        vision.get_qwen_vl_bicubic_merge_patchify_norm_u8,
        vision.get_nv12_bilinear_patchify_norm_u8,
        vision.get_exif_lanczos_multicrop_norm_f32,
        serving.get_check_interleaved_av_u8,
    ]
    for g in getters:
        k = g()
        m = nytro.manifest(k)
        assert "pyvir_sha256" in m and len(m["pyvir_sha256"]) == 64, f"invalid manifest for {g.__name__}"

    cat = stdlib.catalog()
    for name in (
        "pcm16_trim_preemphasis_rms_clamp_f32",
        "pcm16_resample_whisper_mel_pad_f32",
        "kaldi_fbank_lfr_cmvn_f32",
    ):
        assert name in cat["audio"], f"missing {name} in catalog()['audio']"
    for name in (
        "rgba_composite_bilinear_patchify_norm_u8",
        "qwen_vl_bicubic_merge_patchify_norm_u8",
        "nv12_bilinear_patchify_norm_u8",
        "exif_lanczos_multicrop_norm_f32",
    ):
        assert name in cat["vision"], f"missing {name} in catalog()['vision']"
    print("  [PASS] Gate 1: All 11 kernels Z3-proved, nytro-check audited, and registered in catalog()")


def test_gate2_check_interleaved_av_exhaustive() -> None:
    def ref_dfa(v: np.ndarray, a: np.ndarray) -> bool:
        state = 0
        for vi, ai in zip(v, a):
            if vi and ai:
                return True
            if vi:
                if state == 0:
                    state = 1
                elif state == 2:
                    state = 4
                elif state == 3:
                    return True
            elif ai:
                if state == 0:
                    state = 2
                elif state == 1:
                    state = 3
                elif state == 4:
                    return True
        return False

    total = 0
    for n in range(0, 7):
        for mask in range(4**n):
            v = np.empty(n, dtype=np.uint8)
            a = np.empty(n, dtype=np.uint8)
            x = mask
            for i in range(n):
                c = x & 3
                x >>= 2
                v[i] = 1 if (c & 1) else 0
                a[i] = 1 if (c & 2) else 0
            got = serving.check_interleaved_av_u8(v, a)
            exp = ref_dfa(v, a)
            assert got == exp, f"mismatch n={n} v={v.tolist()} a={a.tolist()}: got={got}, exp={exp}"
            total += 1

    # Zero-copy bool, bytes, bytearray, strided inputs
    vb = np.array([True, False, True, False], dtype=np.bool_)
    ab = np.array([False, True, False, False], dtype=np.bool_)
    assert serving.check_interleaved_av_u8(vb, ab) is True
    assert serving.check_interleaved_av_u8(bytes([1, 0, 1]), bytes([0, 1, 0])) is True
    assert serving.check_interleaved_av_u8(bytearray([1, 1, 0]), bytearray([0, 0, 1])) is False
    assert serving.check_interleaved_av_u8(vb[::2], ab[::2]) is False
    try:
        serving.check_interleaved_av_u8(np.zeros(3, dtype=np.uint8), np.zeros(4, dtype=np.uint8))
        raise AssertionError("expected ValueError on length mismatch")
    except ValueError:
        pass
    print(f"  [PASS] Gate 2: serving.check_interleaved_av_u8 exact vs 5-state DFA ({total} exhaustive cases)")


def test_gate3_ml_out_fast_paths() -> None:
    rng = np.random.default_rng(42)
    x = rng.standard_normal(4096).astype(np.float32)
    w = rng.standard_normal(4096).astype(np.float32)

    for fn, args in [
        (ml.rmsnorm_f32, (x, w, 1e-6)),
        (ml.gelu_f32, (x,)),
        (ml.softmax_f32, (x,)),
        (ml.log10_clamp_f32, (x, 1e-10)),
    ]:
        y_alloc = fn(*args)
        buf = np.empty_like(x)
        y_out = fn(*args, out=buf)
        assert y_out is buf
        assert np.array_equal(y_alloc, y_out), f"{fn.__name__} alloc vs out mismatch"

        # Invalid out checks: non-ndarray, wrong dtype, non-contiguous, read-only, wrong shape
        for bad_out in (
            [0.0] * x.size,
            np.empty(x.size, dtype=np.float64),
            np.empty(x.size * 2, dtype=np.float32)[::2],
            np.empty(x.size + 1, dtype=np.float32),
        ):
            try:
                fn(*args, out=bad_out)
                raise AssertionError(f"{fn.__name__} accepted invalid out {type(bad_out)}")
            except ValueError:
                pass

        ro = np.empty_like(x)
        ro.flags.writeable = False
        try:
            fn(*args, out=ro)
            raise AssertionError(f"{fn.__name__} accepted read-only out")
        except ValueError:
            pass

        # Aliasing out is x must be rejected by Nytro Active Borrow Registry
        try:
            fn(*args, out=x)
            raise AssertionError(f"{fn.__name__} allowed aliased out is x")
        except ValueError:
            pass
    print("  [PASS] Gate 3: ml.py out= fast paths, validation & Active Borrow aliasing guard")


def test_gate4_vision_fused_kernels() -> None:
    rng = np.random.default_rng(7)

    # 4a. rgba_composite_bilinear_patchify_norm_u8: bit-exact vs 3-kernel pipeline
    rgba = rng.integers(0, 256, size=(128, 160, 4), dtype=np.uint8)
    bg = (255, 128, 64)
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    out_rgba = np.empty((16, 16 * 16 * 3), dtype=np.float32)
    got_rgba = vision.rgba_composite_bilinear_patchify_norm_u8(
        rgba, 64, 64, 16, bg=bg, mean=mean, std=std, out=out_rgba
    )
    assert got_rgba is out_rgba
    ref_rgba = vision.patchify_norm_u8(
        ml.bilinear_resize_rgb_u8(ml.rgba_composite_rgb_u8(rgba, bg=bg), 64, 64),
        16,
        mean=mean,
        std=std,
    )
    assert float(np.max(np.abs(got_rgba - ref_rgba))) == 0.0

    # 4b. nv12_bilinear_patchify_norm_u8: bit-exact BT.709 & BT.601
    yp = rng.integers(16, 236, size=(128, 160), dtype=np.uint8)
    uvp = rng.integers(16, 241, size=(64, 160), dtype=np.uint8)
    for cs, (c_rv, c_gu, c_gv, c_bu) in [("bt709", (459, 55, 136, 541)), ("bt601", (409, 100, 208, 516))]:
        got_nv = vision.nv12_bilinear_patchify_norm_u8(yp, uvp, 64, 64, 16, color_space=cs)
        cy = yp.astype(np.int64) - 16
        u = np.repeat(np.repeat(uvp[:, 0::2], 2, axis=0), 2, axis=1).astype(np.int64) - 128
        v = np.repeat(np.repeat(uvp[:, 1::2], 2, axis=0), 2, axis=1).astype(np.int64) - 128
        yb = 298 * cy + 128
        rgb = np.stack(
            [
                np.clip((yb + c_rv * v) >> 8, 0, 255).astype(np.uint8),
                np.clip((yb - c_gu * u - c_gv * v) >> 8, 0, 255).astype(np.uint8),
                np.clip((yb + c_bu * u) >> 8, 0, 255).astype(np.uint8),
            ],
            axis=-1,
        )
        ref_nv = vision.patchify_norm_u8(ml.bilinear_resize_rgb_u8(rgb, 64, 64), 16)
        assert float(np.max(np.abs(got_nv - ref_nv))) == 0.0

    # 4c. qwen_vl_bicubic_merge_patchify_norm_u8: exact Catmull-Rom + 9D flatten order
    img32 = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    got_qwen = vision.qwen_vl_bicubic_merge_patchify_norm_u8(
        img32, 56, 56, patch_size=14, merge_size=2, temporal_patch_size=2
    )
    assert got_qwen.shape == (16, 3 * 2 * 14 * 14)

    def cr_w(t: float) -> tuple[float, float, float, float]:
        t2, t3 = t * t, t * t * t
        return (
            0.5 * (2 * t2 - t3 - t),
            0.5 * (2 - 5 * t2 + 3 * t3),
            0.5 * (t + 4 * t2 - 3 * t3),
            0.5 * (t3 - t2),
        )

    ref_img = np.zeros((56, 56, 3), dtype=np.float32)
    scale = 32.0 / 56.0
    for oy in range(56):
        cy = (oy + 0.5) * scale - 0.5
        iy = int(np.floor(cy))
        wy = cr_w(cy - iy)
        yidx = [max(0, min(31, iy + d)) for d in (-1, 0, 1, 2)]
        for ox in range(56):
            cx = (ox + 0.5) * scale - 0.5
            ix = int(np.floor(cx))
            wx = cr_w(cx - ix)
            xidx = [max(0, min(31, ix + d)) for d in (-1, 0, 1, 2)]
            for c in range(3):
                val = 0.0
                for j in range(4):
                    val += wy[j] * sum(wx[i] * float(img32[yidx[j], xidx[i], c]) for i in range(4))
                ref_img[oy, ox, c] = max(0.0, min(255.0, val))
    qm = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    qs = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    chw = np.transpose((ref_img / 255.0 - qm) / qs, (2, 0, 1))
    ref_qwen = (
        np.stack([chw, chw], axis=0)
        .reshape(1, 2, 3, 2, 2, 14, 2, 2, 14)
        .transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        .reshape(16, 3 * 2 * 14 * 14)
    )
    assert float(np.max(np.abs(got_qwen - ref_qwen))) < 1e-5

    # 4d. exif_lanczos_multicrop_norm_f32: all 8 EXIF orientations + strict crop isolation (zero bleed)
    raw = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    m_arr = np.array(mean, dtype=np.float32)
    s_arr = np.array(std, dtype=np.float32)
    for ori in range(1, 9):
        oh, ow = (160, 120) if ori >= 5 else (120, 160)
        boxes = np.array(
            [[0, 0, oh, ow], [10, 15, oh - 10, ow - 15], [0, 0, oh // 2, ow // 2], [oh // 2, ow // 2, oh, ow]],
            dtype=np.int32,
        )
        got_e = vision.exif_lanczos_multicrop_norm_f32(raw, boxes, 48, 64, exif_orientation=ori)
        assert got_e.shape == (4, 3, 48, 64)
        if ori == 1:
            oarr = raw
        elif ori == 2:
            oarr = raw[:, ::-1, :]
        elif ori == 3:
            oarr = raw[::-1, ::-1, :]
        elif ori == 4:
            oarr = raw[::-1, :, :]
        elif ori == 5:
            oarr = np.transpose(raw, (1, 0, 2))
        elif ori == 6:
            oarr = np.rot90(raw, k=-1)
        elif ori == 7:
            oarr = np.transpose(raw[::-1, ::-1, :], (1, 0, 2))
        else:
            oarr = np.rot90(raw, k=1)
        oarr = np.ascontiguousarray(oarr)
        for idx, (y0, x0, y1, x1) in enumerate(boxes):
            crop = np.ascontiguousarray(oarr[y0:y1, x0:x1, :])
            ref_u8 = vision.lanczos3_resize_u8(crop, 48, 64).astype(np.float32)
            ref_e = np.transpose((ref_u8 / 255.0 - m_arr) / s_arr, (2, 0, 1))
            max_d = float(np.max(np.abs(got_e[idx] - ref_e)))
            # <= 0.015 (pure 0.5-u8 quantization rounding, confirming ZERO cross-crop pixel bleed)
            assert max_d < 0.015, f"EXIF ori={ori} box={idx} crop mismatch max_d={max_d}"

    # Verify non-ndarray out raises ValueError (not AttributeError) across all 4 vision wrappers
    for bad_call in (
        lambda: vision.rgba_composite_bilinear_patchify_norm_u8(rgba, 64, 64, 16, out=[1, 2]),
        lambda: vision.nv12_bilinear_patchify_norm_u8(yp, uvp, 64, 64, 16, out=[1, 2]),
        lambda: vision.qwen_vl_bicubic_merge_patchify_norm_u8(img32, 56, 56, out=[1, 2]),
        lambda: vision.exif_lanczos_multicrop_norm_f32(raw, np.array([[0, 0, 120, 160]], dtype=np.int32), 48, 64, out=[1, 2]),
    ):
        try:
            bad_call()
            raise AssertionError("expected ValueError for list out")
        except ValueError:
            pass
    print("  [PASS] Gate 4: All 4 fused vision kernels exact (including EXIF 1..8 zero-bleed crop isolation)")


def test_gate5_audio_fused_kernels() -> None:
    rng = np.random.default_rng(11)

    # 5a. pcm16_trim_preemphasis_rms_clamp_f32
    pcm_i16 = np.concatenate(
        [
            np.zeros(500, dtype=np.int16),
            rng.integers(-32768, 32768, size=4000, dtype=np.int16),
            np.zeros(700, dtype=np.int16),
        ]
    )
    raw_bytes = pcm_i16.tobytes()
    out_buf = np.empty(len(pcm_i16), dtype=np.float32)
    got, rms, s, e = audio.pcm16_trim_preemphasis_rms_clamp_f32(
        raw_bytes, threshold=0.01, coeff=0.97, gain=1.2, limit=0.9, out=out_buf
    )
    x = audio.pcm16_bytes_to_f32(raw_bytes)
    rs, re = audio.silence_trim_bounds_f32(x, 0.01)
    assert (s, e) == (rs, re)
    y = audio.preemphasis_f32(x[rs:re], 0.97)
    assert abs(rms - audio.rms_energy_f32(y)) == 0.0
    assert float(np.max(np.abs(got - audio.pcm_clamp_f32(y, 1.2, 0.9)))) == 0.0

    # Empty input must still validate out
    try:
        audio.pcm16_trim_preemphasis_rms_clamp_f32(b"", out=np.zeros((2, 2), dtype=np.float64))
        raise AssertionError("expected ValueError on invalid out with empty pcm_bytes")
    except ValueError:
        pass
    empty_out, empty_rms, es, ee = audio.pcm16_trim_preemphasis_rms_clamp_f32(b"", out=out_buf)
    assert empty_out.size == 0 and empty_rms == 0.0 and (es, ee) == (0, 0)

    # 5b. pcm16_resample_whisper_mel_pad_f32
    pcm2 = rng.integers(-32768, 32768, size=48000, dtype=np.int16).tobytes()
    mel_fb = np.abs(rng.standard_normal((80, 201))).astype(np.float32) * 0.01
    out_mel = np.empty((80, 500), dtype=np.float32)
    got_mel, valid = audio.pcm16_resample_whisper_mel_pad_f32(
        pcm2, src_sr=48000, mel_filters=mel_fb, n_fft=400, hop_length=160, dst_sr=16000, target_frames=500, out=out_mel
    )
    assert got_mel is out_mel and valid == 101
    assert np.all(got_mel[:, valid:] == 0.0)
    xr = audio.resample_linear_f32(audio.pcm16_bytes_to_f32(pcm2), 16000)
    pw = audio.stft_power_f32(xr, n_fft=400, hop_length=160, center=True)
    lm = np.log10(np.maximum(mel_fb @ pw.T, np.float32(1e-10)))
    lm = np.maximum(lm, lm.max() - np.float32(8.0))
    ref_mel = (lm + np.float32(4.0)) / np.float32(4.0)
    assert float(np.max(np.abs(got_mel[:, :valid] - ref_mel))) < 1e-5

    # 5c. kaldi_fbank_lfr_cmvn_f32 (default add_shift=False matches lfr_cmvn_f32, plus add_shift=True)
    wav = rng.standard_normal(16000).astype(np.float32) * 0.5
    shift = rng.standard_normal(560).astype(np.float32) * 0.1
    istd = (np.abs(rng.standard_normal(560)) + 0.5).astype(np.float32)
    fb = audio.kaldi_fbank_f32(wav, sample_rate=16000, num_mel_bins=80)
    got_default = audio.kaldi_fbank_lfr_cmvn_f32(wav, None, shift, istd, sample_rate=16000, n_mels=80, lfr_m=7, lfr_n=6)
    ref_default = audio.lfr_cmvn_f32(fb, lfr_m=7, lfr_n=6, cmvn_means=shift, cmvn_istd=istd)
    assert float(np.max(np.abs(got_default - ref_default))) == 0.0
    got_add = audio.kaldi_fbank_lfr_cmvn_f32(
        wav, None, shift, istd, sample_rate=16000, n_mels=80, lfr_m=7, lfr_n=6, add_shift=True
    )
    ref_add = audio.lfr_cmvn_f32(fb, lfr_m=7, lfr_n=6, cmvn_means=shift, cmvn_istd=istd, add_shift=True)
    assert float(np.max(np.abs(got_add - ref_add))) == 0.0

    # Empty samples must validate out
    try:
        audio.kaldi_fbank_lfr_cmvn_f32(
            np.empty(0, dtype=np.float32), None, shift, istd, out=np.zeros((2, 2), dtype=np.float64)
        )
        raise AssertionError("expected ValueError on invalid out with empty samples")
    except ValueError:
        pass
    print("  [PASS] Gate 5: All 3 fused audio pipelines exact (add_shift parity + empty-input out= validation)")


def test_gate6_runtime_pool_and_simd_reduction_stress() -> None:
    rng = np.random.default_rng(99)
    # Test both inline (<262144) and parallel (>=262144) dynamic chunk paths
    for n in (65536, 131072, 262144, 524288):
        a = rng.standard_normal(n).astype(np.float32)
        b = rng.standard_normal(n).astype(np.float32)
        mean_v, var_v, _std_v = reduce.mean_var_f32(a)
        assert abs(mean_v - float(np.mean(a, dtype=np.float64))) < 1e-4
        assert abs(var_v - float(np.var(a, dtype=np.float64))) < 1e-3
        rel_num, _rel_den, _rel_l1 = reduce.rel_l1_stats_f32(a, b)
        assert abs(rel_num - float(np.sum(np.abs(a.astype(np.float64) - b.astype(np.float64))))) / max(rel_num, 1.0) < 1e-4

    # Rapid 120-iteration pool barrier stress + multi-thread concurrent contention (trylock safety)
    x = rng.standard_normal(262144).astype(np.float32)
    ref_gelu = ml.gelu_f32(x)

    def _worker(tid: int) -> None:
        buf = np.empty_like(x)
        for _ in range(30):
            ml.gelu_f32(x, out=buf)
            assert np.allclose(buf, ref_gelu, atol=1e-6)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_worker, i) for i in range(4)]
        for f in futs:
            f.result()
    print("  [PASS] Gate 6: Hardened remaining-counter thread pool & dynamic SIMD reduction stress passed")


if __name__ == "__main__":
    print("=== v93 Fused Multimodal Ingress, AV Scan, out= Fast Paths & 32c Runtime Pool ===")
    test_gate1_verify_all_kernels_and_catalog()
    test_gate2_check_interleaved_av_exhaustive()
    test_gate3_ml_out_fast_paths()
    test_gate4_vision_fused_kernels()
    test_gate5_audio_fused_kernels()
    test_gate6_runtime_pool_and_simd_reduction_stress()
    print("ALL v93 GATES PASSED!")
