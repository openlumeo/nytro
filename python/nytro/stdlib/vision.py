"""Pre-verified Vision, Video & Multimodal kernels (`nytro.stdlib.vision`).

Zero-dependency verified replacements for vision/video/multimodal preprocessing
hotspots across `vllm-omni`, `sglang`, and `vllm`:
  - `video_f32_to_gbr_u8` / `get_video_f32_to_gbr_u8` — fused `prange` normalize
    `[-1, 1] -> [0, 1]` + clamp + quantize + de-interleave into 3 contiguous
    `(H, W)` `u8` GBR planes
  - `patchify_norm_u8` / `get_patchify_norm_u8` — multi-core `prange` RGB
    `u8[H, W, 3]` -> normalized `f32[num_patches, patch_size * patch_size * 3]`
  - `lanczos3_resize_u8` / `get_lanczos3_resize_u8` — two-pass separable `prange`
    Lanczos-3 resizer with stack `LocalArray` filter LUT (0 per-row heap allocs)
  - `mrope_positions_3d_i32` / `get_mrope_positions_3d_i32` — single-pass O(L)
    verified `(3, L)` `i32` M-RoPE 3D position builder
"""

from __future__ import annotations

from functools import lru_cache
import math
import struct
import threading
from typing import Any, Optional, Tuple as PyTuple

_VISION_TLS = threading.local()

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    LocalArray,
    MutSlice,
    MutSlice2D,
    MutSlice3D,
    Slice,
    Slice2D,
    Slice3D,
    cols,
    cos,
    dim0,
    dim1,
    dim2,
    ensures,
    exp,
    f32,
    f32_to_u32,
    f64,
    finite,
    i32,
    i64,
    local_array,
    log,
    prange,
    requires,
    rows,
    sin,
    sqrt,
    u32,
    u8,
    verified,
)
from nytro.stdlib.codecs import get_adler32, get_crc32


@lru_cache(maxsize=1)
def get_video_f32_to_gbr_u8() -> Any:
    @verified
    def stdlib_video_f32_to_gbr_u8(src: Slice3D[f32], out: MutSlice3D[u8]) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 3)
        requires(dim0(src) <= 65536)
        requires(dim1(src) <= 65536)
        requires(dim0(out) == 3)
        requires(dim1(out) == dim0(src))
        requires(dim2(out) == dim1(src))
        requires(finite(src))
        ensures(result >= 1)
        h: i64 = dim0(src)
        w: i64 = dim1(src)
        one: f32 = f32(1.0)
        half: f32 = f32(0.5)
        zero: f32 = f32(0.0)
        scale255: f32 = f32(255.0)
        for r in prange(0, h):
            for c in range(0, w):
                vr: f32 = (src[r, c, 0] + one) * half
                vg: f32 = (src[r, c, 1] + one) * half
                vb: f32 = (src[r, c, 2] + one) * half
                if vr < zero:
                    vr = zero
                if vr > one:
                    vr = one
                if vg < zero:
                    vg = zero
                if vg > one:
                    vg = one
                if vb < zero:
                    vb = zero
                if vb > one:
                    vb = one
                qr: i64 = i64(vr * scale255 + half)
                qg: i64 = i64(vg * scale255 + half)
                qb: i64 = i64(vb * scale255 + half)
                if qr < 0:
                    qr = 0
                if qr > 255:
                    qr = 255
                if qg < 0:
                    qg = 0
                if qg > 255:
                    qg = 255
                if qb < 0:
                    qb = 0
                if qb > 255:
                    qb = 255
                out[0, r, c] = u8(qg)
                out[1, r, c] = u8(qb)
                out[2, r, c] = u8(qr)
        return h * w

    return stdlib_video_f32_to_gbr_u8


@lru_cache(maxsize=1)
def get_video_f32_mode_to_gbr_u8() -> Any:
    """Verified `prange` configurable float32 RGB HWC -> planar GBR `(3, H, W)` `u8` quantizer.

    Supports both `[-1, 1]` (`input_01=0`) and `[0, 1]` (`input_01=1`, matching
    `vllm_omni.entrypoints.openai.video_api_utils._PlanarFrameConverter._build_frame`)
    with either round-half-up (`use_rint=0`) or exact IEEE round-half-to-even (`use_rint=1`).
    """

    @verified
    def stdlib_video_f32_mode_to_gbr_u8(
        src: Slice3D[f32],
        input_01: i64,
        use_rint: i64,
        out: MutSlice3D[u8],
    ) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 3)
        requires(dim0(src) <= 65536)
        requires(dim1(src) <= 65536)
        requires(dim0(out) == 3)
        requires(dim1(out) == dim0(src))
        requires(dim2(out) == dim1(src))
        requires(input_01 >= 0)
        requires(input_01 <= 1)
        requires(use_rint >= 0)
        requires(use_rint <= 1)
        requires(finite(src))
        ensures(result >= 1)
        h: i64 = dim0(src)
        w: i64 = dim1(src)
        one: f32 = f32(1.0)
        half: f32 = f32(0.5)
        zero: f32 = f32(0.0)
        scale255: f32 = f32(255.0)
        for r in prange(0, h):
            for c in range(0, w):
                vr: f32 = src[r, c, 0]
                vg: f32 = src[r, c, 1]
                vb: f32 = src[r, c, 2]
                if input_01 == 0:
                    vr = (vr + one) * half
                    vg = (vg + one) * half
                    vb = (vb + one) * half
                if vr < zero:
                    vr = zero
                if vr > one:
                    vr = one
                if vg < zero:
                    vg = zero
                if vg > one:
                    vg = one
                if vb < zero:
                    vb = zero
                if vb > one:
                    vb = one
                sr: f32 = vr * scale255
                sg: f32 = vg * scale255
                sb: f32 = vb * scale255
                qr: i64 = 0
                qg: i64 = 0
                qb: i64 = 0
                if use_rint == 1:
                    qr = i64(sr)
                    if qr < 0:
                        qr = 0
                    if qr > 255:
                        qr = 255
                    rr: f32 = sr - f32(qr)
                    if rr > half or (rr == half and (qr & 1) != 0):
                        qr = qr + 1
                    qg = i64(sg)
                    if qg < 0:
                        qg = 0
                    if qg > 255:
                        qg = 255
                    rg: f32 = sg - f32(qg)
                    if rg > half or (rg == half and (qg & 1) != 0):
                        qg = qg + 1
                    qb = i64(sb)
                    if qb < 0:
                        qb = 0
                    if qb > 255:
                        qb = 255
                    rb: f32 = sb - f32(qb)
                    if rb > half or (rb == half and (qb & 1) != 0):
                        qb = qb + 1
                else:
                    qr = i64(sr + half)
                    qg = i64(sg + half)
                    qb = i64(sb + half)
                if qr < 0:
                    qr = 0
                if qr > 255:
                    qr = 255
                if qg < 0:
                    qg = 0
                if qg > 255:
                    qg = 255
                if qb < 0:
                    qb = 0
                if qb > 255:
                    qb = 255
                out[0, r, c] = u8(qg)
                out[1, r, c] = u8(qb)
                out[2, r, c] = u8(qr)
        return h * w

    return stdlib_video_f32_mode_to_gbr_u8


@lru_cache(maxsize=1)
def get_patchify_norm_u8() -> Any:
    @verified
    def stdlib_patchify_norm_u8(
        src: Slice3D[u8],
        out: MutSlice2D[f32],
        grid_h: i64,
        grid_w: i64,
        patch_size: i64,
        inv_s0: f32,
        inv_s1: f32,
        inv_s2: f32,
        b0: f32,
        b1: f32,
        b2: f32,
    ) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 3)
        requires(dim0(src) <= 65536)
        requires(dim1(src) <= 65536)
        requires(grid_h >= 1)
        requires(grid_w >= 1)
        requires(grid_h <= 4096)
        requires(grid_w <= 4096)
        requires(patch_size >= 1)
        requires(patch_size <= 256)
        requires(rows(out) == grid_h * grid_w)
        requires(cols(out) >= 3)
        requires(cols(out) <= 262144)
        requires(finite(inv_s0))
        requires(finite(inv_s1))
        requires(finite(inv_s2))
        requires(finite(b0))
        requires(finite(b1))
        requires(finite(b2))
        ensures(result >= 1)
        h: i64 = dim0(src)
        w: i64 = dim1(src)
        n_patches: i64 = rows(out)
        out_cols: i64 = cols(out)
        for p in prange(0, n_patches):
            pr: i64 = p // grid_w
            pc: i64 = p - pr * grid_w
            if pr < 0:
                pr = 0
            if pr >= grid_h:
                pr = grid_h - 1
            if pc < 0:
                pc = 0
            if pc >= grid_w:
                pc = grid_w - 1
            y0: i64 = pr * patch_size
            x0: i64 = pc * patch_size
            for dy in range(0, patch_size):
                sy: i64 = y0 + dy
                row_off: i64 = dy * patch_size
                for dx in range(0, patch_size):
                    sx: i64 = x0 + dx
                    c0: i64 = (row_off + dx) * 3
                    if sy >= 0 and sy < h and sx >= 0 and sx < w and c0 >= 0 and c0 + 2 < out_cols:
                        out[p, c0] = f32(src[sy, sx, 0]) * inv_s0 + b0
                        out[p, c0 + 1] = f32(src[sy, sx, 1]) * inv_s1 + b1
                        out[p, c0 + 2] = f32(src[sy, sx, 2]) * inv_s2 + b2
        return n_patches

    return stdlib_patchify_norm_u8


@lru_cache(maxsize=1)
def get_lanczos3_resize_u8() -> Any:
    @verified
    def stdlib_lanczos3_resize_u8(
        src: Slice3D[u8],
        tmp: MutSlice3D[f32],
        out: MutSlice3D[u8],
    ) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 3)
        requires(dim0(src) <= 16384)
        requires(dim1(src) <= 16384)
        requires(dim0(out) >= 1)
        requires(dim1(out) >= 1)
        requires(dim2(out) == 3)
        requires(dim0(out) <= 16384)
        requires(dim1(out) <= 16384)
        requires(dim0(tmp) == dim0(src))
        requires(dim1(tmp) == dim1(out))
        requires(dim2(tmp) == 3)
        ensures(result >= 1)
        ih: i64 = dim0(src)
        iw: i64 = dim1(src)
        oh: i64 = dim0(out)
        ow: i64 = dim1(out)
        # Precompute 3073-entry Lanczos-3 LUT on [0.0, 3.0] (1024 samples/unit, <5e-7 max err)
        lut: LocalArray[f32, 3073] = local_array(f32, 3073)
        lut[0] = f32(1.0)
        pi: f64 = 3.141592653589793
        for idx in range(1, 3072):
            xv: f64 = f64(idx) / 1024.0
            px: f64 = pi * xv
            px3: f64 = px / 3.0
            lut[idx] = f32((sin(px) / px) * (sin(px3) / px3))
        lut[3072] = f32(0.0)
        # Pass 1: Horizontal separable Lanczos-3 pass src[ih, iw, 3] -> tmp[ih, ow, 3]
        scale_x: f64 = f64(iw) / f64(ow)
        fscale_x: f64 = 1.0
        if scale_x > 1.0:
            fscale_x = scale_x
        inv_fs_x: f64 = 1.0 / fscale_x
        support_x: f64 = 3.0 * fscale_x
        for y in prange(0, ih):
            for ox in range(0, ow):
                cx: f64 = (f64(ox) + 0.5) * scale_x - 0.5
                lx: i64 = i64(cx - support_x - 1.0)
                if lx < 0:
                    lx = 0
                if lx >= iw:
                    lx = iw - 1
                rx: i64 = i64(cx + support_x + 1.0)
                if rx < lx:
                    rx = lx
                if rx >= iw:
                    rx = iw - 1
                w_sum: f64 = 0.0
                r_acc: f64 = 0.0
                g_acc: f64 = 0.0
                b_acc: f64 = 0.0
                for kx in range(lx, rx + 1):
                    dx: f64 = (f64(kx) - cx) * inv_fs_x
                    if dx < 0.0:
                        dx = -dx
                    if dx < 3.0:
                        lpos: f64 = dx * 1024.0
                        li: i64 = i64(lpos)
                        if li < 0:
                            li = 0
                        if li > 3071:
                            li = 3071
                        lfrac: f64 = lpos - f64(li)
                        wt: f64 = f64(lut[li]) + lfrac * (f64(lut[li + 1]) - f64(lut[li]))
                        w_sum = w_sum + wt
                        r_acc = r_acc + wt * f64(src[y, kx, 0])
                        g_acc = g_acc + wt * f64(src[y, kx, 1])
                        b_acc = b_acc + wt * f64(src[y, kx, 2])
                if w_sum > 1e-12:
                    inv_w: f64 = 1.0 / w_sum
                    tmp[y, ox, 0] = f32(r_acc * inv_w)
                    tmp[y, ox, 1] = f32(g_acc * inv_w)
                    tmp[y, ox, 2] = f32(b_acc * inv_w)
                else:
                    tmp[y, ox, 0] = f32(src[y, lx, 0])
                    tmp[y, ox, 1] = f32(src[y, lx, 1])
                    tmp[y, ox, 2] = f32(src[y, lx, 2])
        # Pass 2: Vertical separable Lanczos-3 pass tmp[ih, ow, 3] -> out[oh, ow, 3]
        scale_y: f64 = f64(ih) / f64(oh)
        fscale_y: f64 = 1.0
        if scale_y > 1.0:
            fscale_y = scale_y
        inv_fs_y: f64 = 1.0 / fscale_y
        support_y: f64 = 3.0 * fscale_y
        for oy in prange(0, oh):
            cy: f64 = (f64(oy) + 0.5) * scale_y - 0.5
            ly: i64 = i64(cy - support_y - 1.0)
            if ly < 0:
                ly = 0
            if ly >= ih:
                ly = ih - 1
            ry: i64 = i64(cy + support_y + 1.0)
            if ry < ly:
                ry = ly
            if ry >= ih:
                ry = ih - 1
            for ox in range(0, ow):
                w_sum2: f64 = 0.0
                r_acc2: f64 = 0.0
                g_acc2: f64 = 0.0
                b_acc2: f64 = 0.0
                for ky in range(ly, ry + 1):
                    dy: f64 = (f64(ky) - cy) * inv_fs_y
                    if dy < 0.0:
                        dy = -dy
                    if dy < 3.0:
                        lpos2: f64 = dy * 1024.0
                        li2: i64 = i64(lpos2)
                        if li2 < 0:
                            li2 = 0
                        if li2 > 3071:
                            li2 = 3071
                        lfrac2: f64 = lpos2 - f64(li2)
                        wt2: f64 = f64(lut[li2]) + lfrac2 * (f64(lut[li2 + 1]) - f64(lut[li2]))
                        w_sum2 = w_sum2 + wt2
                        r_acc2 = r_acc2 + wt2 * f64(tmp[ky, ox, 0])
                        g_acc2 = g_acc2 + wt2 * f64(tmp[ky, ox, 1])
                        b_acc2 = b_acc2 + wt2 * f64(tmp[ky, ox, 2])
                rf: f64 = 0.0
                gf: f64 = 0.0
                bf: f64 = 0.0
                if w_sum2 > 1e-12:
                    inv_w2: f64 = 1.0 / w_sum2
                    rf = r_acc2 * inv_w2
                    gf = g_acc2 * inv_w2
                    bf = b_acc2 * inv_w2
                else:
                    rf = f64(tmp[ly, ox, 0])
                    gf = f64(tmp[ly, ox, 1])
                    bf = f64(tmp[ly, ox, 2])
                # `not (x >= 0)` also replaces NaN
                if not (rf >= 0.0):
                    rf = 0.0
                if rf > 255.0:
                    rf = 255.0
                if not (gf >= 0.0):
                    gf = 0.0
                if gf > 255.0:
                    gf = 255.0
                if not (bf >= 0.0):
                    bf = 0.0
                if bf > 255.0:
                    bf = 255.0
                qr: i64 = i64(rf + 0.5)
                qg: i64 = i64(gf + 0.5)
                qb: i64 = i64(bf + 0.5)
                out[oy, ox, 0] = u8(qr)
                out[oy, ox, 1] = u8(qg)
                out[oy, ox, 2] = u8(qb)
        return oh * ow

    return stdlib_lanczos3_resize_u8


@lru_cache(maxsize=1)
def get_mrope_positions_3d_i32() -> Any:
    @verified
    def stdlib_mrope_positions_3d_i32(
        token_ids: Slice[i64],
        image_token_id: i64,
        video_token_id: i64,
        image_grids: Slice2D[i32],
        n_images: i64,
        video_grids: Slice2D[i32],
        n_videos: i64,
        out_pos: MutSlice2D[i32],
    ) -> i64:
        requires(len(token_ids) >= 1)
        requires(len(token_ids) <= 10000000)
        requires(rows(image_grids) >= 1)
        requires(cols(image_grids) == 3)
        requires(n_images >= 0)
        requires(n_images <= rows(image_grids))
        requires(rows(video_grids) >= 1)
        requires(cols(video_grids) == 3)
        requires(n_videos >= 0)
        requires(n_videos <= rows(video_grids))
        requires(rows(out_pos) == 3)
        requires(cols(out_pos) == len(token_ids))
        ensures(result >= 0)
        seq_len: i64 = len(token_ids)
        i: i64 = 0
        pos_offset: i64 = 0
        img_idx: i64 = 0
        vid_idx: i64 = 0
        for _step in range(0, seq_len):
            if i >= seq_len:
                break
            tok: i64 = token_ids[i]
            if tok == image_token_id and img_idx < n_images:
                gt: i64 = i64(image_grids[img_idx, 0])
                gh: i64 = i64(image_grids[img_idx, 1])
                gw: i64 = i64(image_grids[img_idx, 2])
                img_idx = img_idx + 1
                if gt >= 1 and gh >= 1 and gw >= 1 and gt <= 100000 and gh <= 100000 and gw <= 100000:
                    for tt in range(0, gt):
                        for hh in range(0, gh):
                            for ww in range(0, gw):
                                if i < seq_len:
                                    out_pos[0, i] = i32(pos_offset + tt)
                                    out_pos[1, i] = i32(pos_offset + hh)
                                    out_pos[2, i] = i32(pos_offset + ww)
                                    i = i + 1
                    max_d: i64 = gt
                    if gh > max_d:
                        max_d = gh
                    if gw > max_d:
                        max_d = gw
                    pos_offset = pos_offset + max_d
                else:
                    out_pos[0, i] = i32(pos_offset)
                    out_pos[1, i] = i32(pos_offset)
                    out_pos[2, i] = i32(pos_offset)
                    pos_offset = pos_offset + 1
                    i = i + 1
            elif tok == video_token_id and vid_idx < n_videos:
                gt2: i64 = i64(video_grids[vid_idx, 0])
                gh2: i64 = i64(video_grids[vid_idx, 1])
                gw2: i64 = i64(video_grids[vid_idx, 2])
                vid_idx = vid_idx + 1
                if gt2 >= 1 and gh2 >= 1 and gw2 >= 1 and gt2 <= 100000 and gh2 <= 100000 and gw2 <= 100000:
                    for tt2 in range(0, gt2):
                        for hh2 in range(0, gh2):
                            for ww2 in range(0, gw2):
                                if i < seq_len:
                                    out_pos[0, i] = i32(pos_offset + tt2)
                                    out_pos[1, i] = i32(pos_offset + hh2)
                                    out_pos[2, i] = i32(pos_offset + ww2)
                                    i = i + 1
                    max_d2: i64 = gt2
                    if gh2 > max_d2:
                        max_d2 = gh2
                    if gw2 > max_d2:
                        max_d2 = gw2
                    pos_offset = pos_offset + max_d2
                else:
                    out_pos[0, i] = i32(pos_offset)
                    out_pos[1, i] = i32(pos_offset)
                    out_pos[2, i] = i32(pos_offset)
                    pos_offset = pos_offset + 1
                    i = i + 1
            else:
                out_pos[0, i] = i32(pos_offset)
                out_pos[1, i] = i32(pos_offset)
                out_pos[2, i] = i32(pos_offset)
                pos_offset = pos_offset + 1
                i = i + 1
        return pos_offset

    return stdlib_mrope_positions_3d_i32


@lru_cache(maxsize=1)
def get_bicubic_resize_u8() -> Any:
    @verified
    def stdlib_bicubic_resize_u8(
        src: Slice3D[u8],
        tmp: MutSlice3D[u8],
        x_bounds: MutSlice2D[i32],
        x_coeffs: MutSlice2D[i32],
        y_bounds: MutSlice2D[i32],
        y_coeffs: MutSlice2D[i32],
        out: MutSlice3D[u8],
    ) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 3)
        requires(dim0(src) <= 16384)
        requires(dim1(src) <= 16384)
        requires(dim0(out) >= 1)
        requires(dim1(out) >= 1)
        requires(dim2(out) == 3)
        requires(dim0(out) <= 16384)
        requires(dim1(out) <= 16384)
        requires(dim0(tmp) == dim0(src))
        requires(dim1(tmp) == dim1(out))
        requires(dim2(tmp) == 3)
        requires(rows(x_bounds) == dim1(out))
        requires(cols(x_bounds) == 2)
        requires(rows(x_coeffs) == dim1(out))
        requires(cols(x_coeffs) >= 1)
        requires(cols(x_coeffs) <= 65536)
        requires(rows(y_bounds) == dim0(out))
        requires(cols(y_bounds) == 2)
        requires(rows(y_coeffs) == dim0(out))
        requires(cols(y_coeffs) >= 1)
        requires(cols(y_coeffs) <= 65536)
        ensures(result >= 1)
        ih: i64 = dim0(src)
        iw: i64 = dim1(src)
        oh: i64 = dim0(out)
        ow: i64 = dim1(out)
        kx_max: i64 = cols(x_coeffs)
        ky_max: i64 = cols(y_coeffs)

        # Precompute Pillow-exact Keys cubic (a = -0.5) horizontal 22-bit fixed-point table
        scale_x: f64 = f64(iw) / f64(ow)
        fscale_x: f64 = scale_x
        if fscale_x < 1.0:
            fscale_x = 1.0
        support_x: f64 = 2.0 * fscale_x
        ss_x: f64 = 1.0 / fscale_x
        for ox in range(0, ow):
            cx: f64 = (f64(ox) + 0.5) * scale_x
            xmin_f: f64 = cx - support_x + 0.5
            xmin: i64 = 0
            if xmin_f > 0.0:
                xmin = i64(xmin_f)
            if xmin < 0:
                xmin = 0
            if xmin >= iw:
                xmin = iw - 1
            xmax_f: f64 = cx + support_x + 0.5
            xmax: i64 = 0
            if xmax_f > 0.0:
                xmax = i64(xmax_f)
            if xmax < 0:
                xmax = 0
            if xmax > iw:
                xmax = iw
            if xmax <= xmin:
                xmax = xmin + 1
            cnt: i64 = xmax - xmin
            if cnt < 1:
                cnt = 1
            if cnt > kx_max:
                cnt = kx_max
            x_bounds[ox, 0] = i32(xmin)
            x_bounds[ox, 1] = i32(cnt)
            ww: f64 = 0.0
            for k in range(0, cnt):
                dx: f64 = (f64(xmin + k) - cx + 0.5) * ss_x
                if dx < 0.0:
                    dx = -dx
                w: f64 = 0.0
                if dx < 1.0:
                    w = (1.5 * dx - 2.5) * dx * dx + 1.0
                elif dx < 2.0:
                    w = (((2.5 - 0.5 * dx) * dx - 4.0) * dx) + 2.0
                ww = ww + w
            if ww > 1e-12:
                inv_ww: f64 = 1.0 / ww
                for k in range(0, cnt):
                    dx2: f64 = (f64(xmin + k) - cx + 0.5) * ss_x
                    if dx2 < 0.0:
                        dx2 = -dx2
                    w2: f64 = 0.0
                    if dx2 < 1.0:
                        w2 = (1.5 * dx2 - 2.5) * dx2 * dx2 + 1.0
                    elif dx2 < 2.0:
                        w2 = (((2.5 - 0.5 * dx2) * dx2 - 4.0) * dx2) + 2.0
                    sc: f64 = min(max((w2 * inv_ww) * 4194304.0, -2147483647.0), 2147483646.0)
                    if k < kx_max:
                        if sc < 0.0:
                            x_coeffs[ox, k] = i32(sc - 0.5)
                        else:
                            x_coeffs[ox, k] = i32(sc + 0.5)
            else:
                x_coeffs[ox, 0] = i32(4194304)
                for k in range(1, cnt):
                    if k < kx_max:
                        x_coeffs[ox, k] = i32(0)

        # Precompute Pillow-exact Keys cubic (a = -0.5) vertical 22-bit fixed-point table
        scale_y: f64 = f64(ih) / f64(oh)
        fscale_y: f64 = scale_y
        if fscale_y < 1.0:
            fscale_y = 1.0
        support_y: f64 = 2.0 * fscale_y
        ss_y: f64 = 1.0 / fscale_y
        for oy in range(0, oh):
            cy: f64 = (f64(oy) + 0.5) * scale_y
            ymin_f: f64 = cy - support_y + 0.5
            ymin: i64 = 0
            if ymin_f > 0.0:
                ymin = i64(ymin_f)
            if ymin < 0:
                ymin = 0
            if ymin >= ih:
                ymin = ih - 1
            ymax_f: f64 = cy + support_y + 0.5
            ymax: i64 = 0
            if ymax_f > 0.0:
                ymax = i64(ymax_f)
            if ymax < 0:
                ymax = 0
            if ymax > ih:
                ymax = ih
            if ymax <= ymin:
                ymax = ymin + 1
            ycnt: i64 = ymax - ymin
            if ycnt < 1:
                ycnt = 1
            if ycnt > ky_max:
                ycnt = ky_max
            y_bounds[oy, 0] = i32(ymin)
            y_bounds[oy, 1] = i32(ycnt)
            ww_y: f64 = 0.0
            for k in range(0, ycnt):
                dy: f64 = (f64(ymin + k) - cy + 0.5) * ss_y
                if dy < 0.0:
                    dy = -dy
                wy: f64 = 0.0
                if dy < 1.0:
                    wy = (1.5 * dy - 2.5) * dy * dy + 1.0
                elif dy < 2.0:
                    wy = (((2.5 - 0.5 * dy) * dy - 4.0) * dy) + 2.0
                ww_y = ww_y + wy
            if ww_y > 1e-12:
                inv_ww_y: f64 = 1.0 / ww_y
                for k in range(0, ycnt):
                    dy2: f64 = (f64(ymin + k) - cy + 0.5) * ss_y
                    if dy2 < 0.0:
                        dy2 = -dy2
                    wy2: f64 = 0.0
                    if dy2 < 1.0:
                        wy2 = (1.5 * dy2 - 2.5) * dy2 * dy2 + 1.0
                    elif dy2 < 2.0:
                        wy2 = (((2.5 - 0.5 * dy2) * dy2 - 4.0) * dy2) + 2.0
                    scy: f64 = min(max((wy2 * inv_ww_y) * 4194304.0, -2147483647.0), 2147483646.0)
                    if k < ky_max:
                        if scy < 0.0:
                            y_coeffs[oy, k] = i32(scy - 0.5)
                        else:
                            y_coeffs[oy, k] = i32(scy + 0.5)
            else:
                y_coeffs[oy, 0] = i32(4194304)
                for k in range(1, ycnt):
                    if k < ky_max:
                        y_coeffs[oy, k] = i32(0)

        # Pass 1: Horizontal separable Q22 fixed-point pass src[ih, iw, 3] -> tmp[ih, ow, 3]
        for y in prange(0, ih):
            for ox in range(0, ow):
                x0: i64 = i64(x_bounds[ox, 0])
                xc: i64 = i64(x_bounds[ox, 1])
                if x0 < 0:
                    x0 = 0
                if x0 >= iw:
                    x0 = iw - 1
                if xc < 0:
                    xc = 0
                if xc > kx_max:
                    xc = kx_max
                s0: i64 = 2097152
                s1: i64 = 2097152
                s2: i64 = 2097152
                for k in range(0, xc):
                    if k < kx_max:
                        sx: i64 = x0 + k
                        if sx >= 0 and sx < iw:
                            cf: i64 = i64(x_coeffs[ox, k])
                            if cf < -8388608:
                                cf = -8388608
                            if cf > 8388608:
                                cf = 8388608
                            s0 = s0 + i64(src[y, sx, 0]) * cf
                            s1 = s1 + i64(src[y, sx, 1]) * cf
                            s2 = s2 + i64(src[y, sx, 2]) * cf
                q0: i64 = 0
                q1: i64 = 0
                q2: i64 = 0
                if s0 > 0:
                    q0 = s0 >> 22
                    if q0 > 255:
                        q0 = 255
                if s1 > 0:
                    q1 = s1 >> 22
                    if q1 > 255:
                        q1 = 255
                if s2 > 0:
                    q2 = s2 >> 22
                    if q2 > 255:
                        q2 = 255
                tmp[y, ox, 0] = u8(q0)
                tmp[y, ox, 1] = u8(q1)
                tmp[y, ox, 2] = u8(q2)

        # Pass 2: Vertical separable Q22 fixed-point pass tmp[ih, ow, 3] -> out[oh, ow, 3]
        # Register-only Q22 accumulators (0 per-row heap allocs, row-disjoint prange!)
        for oy in prange(0, oh):
            y0: i64 = i64(y_bounds[oy, 0])
            yc: i64 = i64(y_bounds[oy, 1])
            if y0 < 0:
                y0 = 0
            if y0 >= ih:
                y0 = ih - 1
            if yc < 0:
                yc = 0
            if yc > ky_max:
                yc = ky_max
            for ox in range(0, ow):
                v0: i64 = 2097152
                v1: i64 = 2097152
                v2: i64 = 2097152
                for k in range(0, yc):
                    if k < ky_max:
                        sy: i64 = y0 + k
                        if sy >= 0 and sy < ih:
                            cfy: i64 = i64(y_coeffs[oy, k])
                            if cfy < -8388608:
                                cfy = -8388608
                            if cfy > 8388608:
                                cfy = 8388608
                            v0 = v0 + i64(tmp[sy, ox, 0]) * cfy
                            v1 = v1 + i64(tmp[sy, ox, 1]) * cfy
                            v2 = v2 + i64(tmp[sy, ox, 2]) * cfy
                r0: i64 = 0
                r1: i64 = 0
                r2: i64 = 0
                if v0 > 0:
                    r0 = v0 >> 22
                    if r0 > 255:
                        r0 = 255
                if v1 > 0:
                    r1 = v1 >> 22
                    if r1 > 255:
                        r1 = 255
                if v2 > 0:
                    r2 = v2 >> 22
                    if r2 > 255:
                        r2 = 255
                out[oy, ox, 0] = u8(r0)
                out[oy, ox, 1] = u8(r1)
                out[oy, ox, 2] = u8(r2)
        return oh * ow

    return stdlib_bicubic_resize_u8


@lru_cache(maxsize=1)
def get_png_pack_stored_deflate_u8() -> Any:
    @verified
    def stdlib_png_pack_stored_deflate_u8(
        src_rows: Slice2D[u8],
        full_blocks: MutSlice2D[u8],
        tail_block: MutSlice[u8],
        n_full: i64,
        tail_raw_len: i64,
    ) -> i64:
        requires(rows(src_rows) >= 1)
        requires(cols(src_rows) >= 1)
        requires(rows(src_rows) <= 65536)
        requires(cols(src_rows) <= 262144)
        requires(rows(full_blocks) >= 1)
        requires(rows(full_blocks) <= 100000000)
        requires(cols(full_blocks) == 65540)
        requires(n_full >= 0)
        requires(n_full <= rows(full_blocks))
        requires(tail_raw_len >= 0)
        requires(tail_raw_len <= 65534)
        requires(len(tail_block) >= 5)
        requires(len(tail_block) >= 5 + tail_raw_len)
        ensures(result >= 0)
        h: i64 = rows(src_rows)
        row_bytes: i64 = cols(src_rows)
        stride: i64 = row_bytes + 1

        # Single-pass prange over all full 65535-byte stored DEFLATE blocks (row-disjoint writes!)
        for b in prange(0, n_full):
            is_last: i64 = 0
            if b == n_full - 1 and tail_raw_len == 0:
                is_last = 1
            full_blocks[b, 0] = u8(is_last)
            full_blocks[b, 1] = u8(255)
            full_blocks[b, 2] = u8(255)
            full_blocks[b, 3] = u8(0)
            full_blocks[b, 4] = u8(0)
            raw_pos: i64 = b * 65535
            r: i64 = raw_pos // stride
            col_in_row: i64 = raw_pos - r * stride
            dst: i64 = 5
            rem: i64 = 65535
            for _step in range(0, 65535):
                if rem <= 0 or r >= h:
                    break
                if col_in_row == 0:
                    if dst >= 5 and dst < 65540:
                        full_blocks[b, dst] = u8(0)
                    dst = dst + 1
                    rem = rem - 1
                    col_in_row = 1
                if rem > 0 and r >= 0 and r < h:
                    pix_off: i64 = col_in_row - 1
                    avail: i64 = row_bytes - pix_off
                    take: i64 = rem
                    if avail < take:
                        take = avail
                    if (
                        pix_off >= 0
                        and take > 0
                        and pix_off + take <= row_bytes
                        and dst >= 5
                        and dst + take <= 65540
                    ):
                        for k in range(0, take):
                            dk: i64 = dst + k
                            pk: i64 = pix_off + k
                            if dk >= 0 and dk < 65540 and pk >= 0 and pk < row_bytes:
                                full_blocks[b, dk] = src_rows[r, pk]
                        dst = dst + take
                        rem = rem - take
                        col_in_row = col_in_row + take
                        if col_in_row >= stride:
                            col_in_row = 0
                            r = r + 1
                    else:
                        break

        # Final partial stored DEFLATE block (<= 65534 bytes, sequential tail)
        if tail_raw_len > 0:
            nlen: i64 = 65535 - tail_raw_len
            tail_block[0] = u8(1)
            tail_block[1] = u8(tail_raw_len & 255)
            tail_block[2] = u8((tail_raw_len >> 8) & 255)
            tail_block[3] = u8(nlen & 255)
            tail_block[4] = u8((nlen >> 8) & 255)
            t_raw_pos: i64 = n_full * 65535
            tr: i64 = t_raw_pos // stride
            t_col: i64 = t_raw_pos - tr * stride
            tdst: i64 = 5
            trem: i64 = tail_raw_len
            tcap: i64 = len(tail_block)
            for _tstep in range(0, 65535):
                if trem <= 0 or tr >= h:
                    break
                if t_col == 0:
                    if tdst >= 5 and tdst < tcap:
                        tail_block[tdst] = u8(0)
                    tdst = tdst + 1
                    trem = trem - 1
                    t_col = 1
                if trem > 0 and tr >= 0 and tr < h:
                    tpix: i64 = t_col - 1
                    tavail: i64 = row_bytes - tpix
                    ttake: i64 = trem
                    if tavail < ttake:
                        ttake = tavail
                    if (
                        tpix >= 0
                        and ttake > 0
                        and tpix + ttake <= row_bytes
                        and tdst >= 5
                        and tdst + ttake <= tcap
                    ):
                        for k in range(0, ttake):
                            tdk: i64 = tdst + k
                            tpk: i64 = tpix + k
                            if tdk >= 0 and tdk < tcap and tpk >= 0 and tpk < row_bytes:
                                tail_block[tdk] = src_rows[tr, tpk]
                        tdst = tdst + ttake
                        trem = trem - ttake
                        t_col = t_col + ttake
                        if t_col >= stride:
                            t_col = 0
                            tr = tr + 1
                    else:
                        break
        return n_full * 65535 + tail_raw_len

    return stdlib_png_pack_stored_deflate_u8


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------


def video_f32_to_gbr_u8(
    frame_hwc: Any,
    *,
    input_range: str = "-1_1",
    round_mode: str = "half_up",
    out: Optional[Any] = None,
) -> Any:
    """Fused `prange` normalize + clamp + quantize + GBR planar `(3, H, W)` `u8`.

    Parameters:
      - `input_range`: `"-1_1"` (default, maps `[-1, 1] -> [0, 1]`) or `"0_1"` (clamps `[0, 1]`).
      - `round_mode`: `"half_up"` (default, `i64(x * 255 + 0.5)`) or `"rint"` (exact IEEE
        round-half-to-even matching `np.rint` / `vllm-omni` `video_api_utils.py`).
      - `out`: optional writable C-contiguous `uint8` array of shape `(3, H, W)`.
    """
    if np is None:
        raise ImportError("video_f32_to_gbr_u8 requires numpy for 3D tensor inputs")
    if input_range not in ("-1_1", "0_1"):
        raise ValueError(f"Unsupported input_range {input_range!r}; expected '-1_1' or '0_1'")
    if round_mode not in ("half_up", "rint"):
        raise ValueError(f"Unsupported round_mode {round_mode!r}; expected 'half_up' or 'rint'")
    src = np.ascontiguousarray(frame_hwc, dtype=np.float32)
    if src.ndim != 3 or src.shape[2] != 3:
        raise ValueError(f"video_f32_to_gbr_u8 expects shape (H, W, 3), got {src.shape}")
    h, w, _ = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    if out is None:
        oa = np.empty((3, h, w), dtype=np.uint8)
    else:
        if not (
            isinstance(out, np.ndarray)
            and out.dtype == np.uint8
            and out.shape == (3, h, w)
            and out.flags.c_contiguous
            and out.flags.writeable
        ):
            raise ValueError(
                f"video_f32_to_gbr_u8: out must be a writable C-contiguous uint8 numpy.ndarray of shape (3, {h}, {w})"
            )
        oa = out
    if h == 0 or w == 0:
        return oa
    if input_range == "-1_1" and round_mode == "half_up":
        get_video_f32_to_gbr_u8()(src, oa)
    else:
        get_video_f32_mode_to_gbr_u8()(
            src,
            1 if input_range == "0_1" else 0,
            1 if round_mode == "rint" else 0,
            oa,
        )
    return oa


def patchify_norm_u8(
    image_hwc: Any,
    patch_size: int,
    mean: PyTuple[float, float, float] = (0.485, 0.456, 0.406),
    std: PyTuple[float, float, float] = (0.229, 0.224, 0.225),
) -> Any:
    """Multi-core `prange` RGB `u8[H, W, 3]` -> normalized `f32[num_patches, patch_size*patch_size*3]`."""
    if np is None:
        raise ImportError("patchify_norm_u8 requires numpy for 3D image inputs")
    ps = int(patch_size)
    if ps < 1 or ps > 256:
        raise ValueError(f"patch_size must be in [1, 256], got {ps}")
    src = np.ascontiguousarray(image_hwc, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 3:
        raise ValueError(f"patchify_norm_u8 expects shape (H, W, 3), got {src.shape}")
    h, w, _ = src.shape
    if h == 0 or w == 0:
        return np.empty((0, ps * ps * 3), dtype=np.float32)
    if h % ps != 0 or w % ps != 0:
        raise ValueError(f"image shape ({h}, {w}) must be divisible by patch_size={ps}")
    m0, m1, m2 = float(mean[0]), float(mean[1]), float(mean[2])
    s0, s1, s2 = float(std[0]), float(std[1]), float(std[2])
    if any(not math.isfinite(v) or v == 0.0 for v in (s0, s1, s2)):
        raise ValueError(f"std entries must be finite and non-zero, got {std!r}")
    if any(not math.isfinite(v) for v in (m0, m1, m2)):
        raise ValueError(f"mean entries must be finite, got {mean!r}")
    inv_s0 = float(np.float32(1.0 / (255.0 * s0)))
    inv_s1 = float(np.float32(1.0 / (255.0 * s1)))
    inv_s2 = float(np.float32(1.0 / (255.0 * s2)))
    b0 = float(np.float32(-m0 / s0))
    b1 = float(np.float32(-m1 / s1))
    b2 = float(np.float32(-m2 / s2))
    grid_h = h // ps
    grid_w = w // ps
    out = np.empty((grid_h * grid_w, ps * ps * 3), dtype=np.float32)
    get_patchify_norm_u8()(src, out, grid_h, grid_w, ps, inv_s0, inv_s1, inv_s2, b0, b1, b2)
    return out


def lanczos3_resize_u8(image_hwc: Any, out_h: int, out_w: int) -> Any:
    """Two-pass separable `prange` Lanczos-3 RGB `u8` resizer with stack `LocalArray` filter LUT."""
    if np is None:
        raise ImportError("lanczos3_resize_u8 requires numpy for 3D image inputs")
    oh = int(out_h)
    ow = int(out_w)
    if oh < 0 or ow < 0:
        raise ValueError(f"out_h and out_w must be >= 0, got ({oh}, {ow})")
    src = np.ascontiguousarray(image_hwc, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 3:
        raise ValueError(f"lanczos3_resize_u8 expects shape (H, W, 3), got {src.shape}")
    ih, iw, _ = src.shape
    if ih == 0 or iw == 0 or oh == 0 or ow == 0:
        return np.empty((oh, ow, 3), dtype=np.uint8)
    tmp = np.empty((ih, ow, 3), dtype=np.float32)
    out = np.empty((oh, ow, 3), dtype=np.uint8)
    get_lanczos3_resize_u8()(src, tmp, out)
    return out


def mrope_positions_3d_i32(
    token_ids: Any,
    image_token_id: int,
    video_token_id: int,
    image_grids_thw: Optional[Any] = None,
    video_grids_thw: Optional[Any] = None,
) -> Any:
    """Single-pass O(L) verified `(3, L)` `i32` M-RoPE 3D position builder."""
    if np is None:
        raise ImportError("mrope_positions_3d_i32 requires numpy for 2D grid/output arrays")
    tids = np.ascontiguousarray(token_ids, dtype=np.int64).ravel()
    if tids.size == 0:
        return np.empty((3, 0), dtype=np.int32)

    if image_grids_thw is None:
        ig = np.zeros((1, 3), dtype=np.int32)
        n_img = 0
    else:
        ig_raw = np.ascontiguousarray(image_grids_thw, dtype=np.int32)
        if ig_raw.size == 0:
            ig = np.zeros((1, 3), dtype=np.int32)
            n_img = 0
        else:
            if ig_raw.ndim != 2 or ig_raw.shape[1] != 3:
                raise ValueError(f"image_grids_thw must have shape (N, 3), got {ig_raw.shape}")
            ig = ig_raw
            n_img = int(ig.shape[0])

    if video_grids_thw is None:
        vg = np.zeros((1, 3), dtype=np.int32)
        n_vid = 0
    else:
        vg_raw = np.ascontiguousarray(video_grids_thw, dtype=np.int32)
        if vg_raw.size == 0:
            vg = np.zeros((1, 3), dtype=np.int32)
            n_vid = 0
        else:
            if vg_raw.ndim != 2 or vg_raw.shape[1] != 3:
                raise ValueError(f"video_grids_thw must have shape (N, 3), got {vg_raw.shape}")
            vg = vg_raw
            n_vid = int(vg.shape[0])

    out_pos = np.empty((3, tids.size), dtype=np.int32)
    get_mrope_positions_3d_i32()(
        tids,
        int(image_token_id),
        int(video_token_id),
        ig,
        n_img,
        vg,
        n_vid,
        out_pos,
    )
    return out_pos


def bicubic_resize_u8(image_hwc: Any, out_h: int, out_w: int) -> Any:
    """Pillow-exact two-pass separable `prange` Keys cubic (`a = -0.5`) RGB `u8` resizer.

    Matches Pillow's `ImagingResampleHorizontal`/`Vertical` (`libImaging/Resample.c`) with
    exact antialiasing support scaling (`support = 2.0 * max(1.0, in_dim / out_dim)`),
    center-aligned coordinates, and 22-bit fixed-point `i32` coefficients (`clip8(val >> 22)`),
    with zero per-row heap allocations and multi-core `prange` scaling.
    """
    if np is None:
        raise ImportError("bicubic_resize_u8 requires numpy for 3D image inputs")
    oh = int(out_h)
    ow = int(out_w)
    if oh < 0 or ow < 0:
        raise ValueError(f"out_h and out_w must be >= 0, got ({oh}, {ow})")
    src = np.ascontiguousarray(image_hwc, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 3:
        raise ValueError(f"bicubic_resize_u8 expects shape (H, W, 3), got {src.shape}")
    ih, iw, _ = src.shape
    if ih == 0 or iw == 0 or oh == 0 or ow == 0:
        return np.empty((oh, ow, 3), dtype=np.uint8)
    support_x = 2.0 * max(1.0, iw / ow)
    support_y = 2.0 * max(1.0, ih / oh)
    kx_max = int(math.ceil(support_x)) * 2 + 1
    ky_max = int(math.ceil(support_y)) * 2 + 1
    tmp = np.empty((ih, ow, 3), dtype=np.uint8)
    x_bounds = np.empty((ow, 2), dtype=np.int32)
    x_coeffs = np.empty((ow, kx_max), dtype=np.int32)
    y_bounds = np.empty((oh, 2), dtype=np.int32)
    y_coeffs = np.empty((oh, ky_max), dtype=np.int32)
    out = np.empty((oh, ow, 3), dtype=np.uint8)
    get_bicubic_resize_u8()(src, tmp, x_bounds, x_coeffs, y_bounds, y_coeffs, out)
    return out


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_IEND_CHUNK = b"\x00\x00\x00\x00IEND\xaeB`\x82"
_PNG_DUMMY_FULL: Any = None
_PNG_DUMMY_TAIL: Any = None


def _adler32_combine(a1: int, a2: int, len2: int) -> int:
    """Exact O(1) RFC 1950 Adler-32 combination of adjacent blocks."""
    mod = 65521
    s1 = a1 & 0xFFFF
    s2 = (a1 >> 16) & 0xFFFF
    b1 = a2 & 0xFFFF
    b2 = (a2 >> 16) & 0xFFFF
    rem = len2 % mod
    new_s1 = (s1 + b1 - 1) % mod
    new_s2 = (s2 + rem * (s1 - 1) + b2) % mod
    return (new_s2 << 16) | new_s1


def encode_png_uncompressed_u8(image_hwc: Any) -> bytes:
    """Zero-copy RFC 2083 uncompressed PNG encoder for `(H, W, 3)` RGB or `(H, W, 4)` RGBA `u8`.

    Allocates a single contiguous output PNG buffer and writes scanline filter bytes (`0x00`),
    pixel rows, and 5-byte stored DEFLATE 65535-byte block headers directly into it in ONE
    `prange`-parallel verified C11 pass, followed by SIMD-accelerated verified `adler32` and
    hardware-accelerated verified `crc32`.
    """
    global _PNG_DUMMY_FULL, _PNG_DUMMY_TAIL
    if np is None:
        raise ImportError("encode_png_uncompressed_u8 requires numpy for 3D image inputs")
    src = np.ascontiguousarray(image_hwc, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] not in (3, 4):
        raise ValueError(
            f"encode_png_uncompressed_u8 expects shape (H, W, 3) or (H, W, 4), got {src.shape}"
        )
    h, w, c = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    if h < 1 or w < 1:
        raise ValueError(f"encode_png_uncompressed_u8 requires H >= 1 and W >= 1, got ({h}, {w})")

    color_type = 2 if c == 3 else 6
    row_bytes = w * c
    raw_len = h * (row_bytes + 1)
    n_full = raw_len // 65535
    tail_raw_len = raw_len - n_full * 65535
    num_blocks = n_full + (1 if tail_raw_len > 0 else 0)
    deflate_len = raw_len + 5 * num_blocks
    idat_data_len = 2 + deflate_len + 4  # zlib header (2) + stored DEFLATE + Adler-32 (4)

    # Layout: 8 (sig) + 25 (IHDR) + 8 (IDAT len+type) + idat_data_len + 4 (IDAT crc) + 12 (IEND)
    ihdr_off = 8
    idat_off = 33
    idat_type_off = idat_off + 4
    zlib_off = idat_off + 8
    blocks_off = zlib_off + 2
    adler_off = blocks_off + deflate_len
    idat_crc_off = adler_off + 4
    iend_off = idat_crc_off + 4
    total_size = iend_off + 12

    out = np.empty(total_size, dtype=np.uint8)
    mv = memoryview(out)

    # 1. PNG signature + IHDR chunk
    crc_fn = get_crc32()
    adler_fn = get_adler32()
    ihdr_body = struct.pack(">4sIIBBBBB", b"IHDR", w, h, 8, color_type, 0, 0, 0)
    ihdr_crc = int(crc_fn(np.frombuffer(ihdr_body, dtype=np.uint8)))
    mv[0:8] = _PNG_SIGNATURE
    mv[ihdr_off : ihdr_off + 4] = struct.pack(">I", 13)
    mv[ihdr_off + 4 : ihdr_off + 21] = ihdr_body
    mv[ihdr_off + 21 : ihdr_off + 25] = struct.pack(">I", ihdr_crc)

    # 2. IDAT header + zlib header (CMF=0x78, FLG=0x01)
    mv[idat_off : idat_off + 8] = struct.pack(">I4s", idat_data_len, b"IDAT")
    out[zlib_off] = 0x78
    out[zlib_off + 1] = 0x01

    # 3. Single-pass prange pack of stored DEFLATE headers + scanline filter 0x00 + pixel rows
    src_rows = src.reshape(h, row_bytes)
    if n_full > 0:
        full_view = out[blocks_off : blocks_off + n_full * 65540].reshape(n_full, 65540)
    else:
        if _PNG_DUMMY_FULL is None:
            _PNG_DUMMY_FULL = np.zeros((1, 65540), dtype=np.uint8)
        full_view = _PNG_DUMMY_FULL

    tail_off = blocks_off + n_full * 65540
    if tail_raw_len > 0:
        tail_view = out[tail_off : tail_off + 5 + tail_raw_len]
    else:
        if _PNG_DUMMY_TAIL is None:
            _PNG_DUMMY_TAIL = np.zeros(5, dtype=np.uint8)
        tail_view = _PNG_DUMMY_TAIL

    get_png_pack_stored_deflate_u8()(src_rows, full_view, tail_view, n_full, tail_raw_len)

    # 4. Zero-copy SIMD Adler-32 over packed contiguous block payloads + O(1) RFC 1950 combine
    adler_acc = 1
    for b in range(n_full):
        blk_adler = int(adler_fn(full_view[b, 5:]))
        adler_acc = _adler32_combine(adler_acc, blk_adler, 65535)
    if tail_raw_len > 0:
        tail_adler = int(adler_fn(tail_view[5 : 5 + tail_raw_len]))
        adler_acc = _adler32_combine(adler_acc, tail_adler, tail_raw_len)
    mv[adler_off : adler_off + 4] = struct.pack(">I", adler_acc)

    # 5. Hardware/Slicing-by-8 verified CRC-32 over contiguous IDAT type + payload + IEND
    idat_crc = int(crc_fn(out[idat_type_off:idat_crc_off]))
    mv[idat_crc_off : idat_crc_off + 4] = struct.pack(">I", idat_crc)
    mv[iend_off:total_size] = _PNG_IEND_CHUNK
    mv.release()
    return out.tobytes()


def _validate_vision_out_f32(
    out: Any, expected_shape: PyTuple[int, ...], fn_name: str
) -> Any:
    if not isinstance(out, np.ndarray):
        raise ValueError(
            f"{fn_name} expects out to be a numpy.ndarray, got {type(out).__name__}"
        )
    if out.dtype != np.float32:
        raise ValueError(f"{fn_name} expects out dtype float32, got {out.dtype}")
    if not out.flags.c_contiguous:
        raise ValueError(f"{fn_name} expects out to be C-contiguous")
    if not out.flags.writeable:
        raise ValueError(f"{fn_name} expects out to be writeable")
    if out.shape != expected_shape:
        raise ValueError(
            f"{fn_name} expects out shape {expected_shape}, got {out.shape}"
        )
    return out


@lru_cache(maxsize=1)
def get_rgba_composite_bilinear_patchify_norm_u8() -> Any:
    """Single-pass fused RGBA alpha-composite -> Q12 bilinear resize -> patchify+norm `f32`.

    Zero intermediate RGB or resized buffers. Mathematically bit-exact with
    `ml.rgba_composite_rgb_u8 -> ml.bilinear_resize_rgb_u8 -> vision.patchify_norm_u8`.
    """

    @verified
    def stdlib_rgba_composite_bilinear_patchify_norm_u8(
        src: Slice3D[u8],
        out: MutSlice2D[f32],
        out_h: i64,
        out_w: i64,
        grid_h: i64,
        grid_w: i64,
        patch_size: i64,
        bg0: i64,
        bg1: i64,
        bg2: i64,
        inv_s0: f32,
        inv_s1: f32,
        inv_s2: f32,
        b0: f32,
        b1: f32,
        b2: f32,
    ) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 4)
        requires(dim0(src) <= 16384)
        requires(dim1(src) <= 16384)
        requires(out_h >= 1)
        requires(out_w >= 1)
        requires(out_h <= 4096)
        requires(out_w <= 4096)
        requires(grid_h >= 1)
        requires(grid_w >= 1)
        requires(grid_h <= 4096)
        requires(grid_w <= 4096)
        requires(patch_size >= 1)
        requires(patch_size <= 256)
        requires(out_h == grid_h * patch_size)
        requires(out_w == grid_w * patch_size)
        requires(rows(out) == grid_h * grid_w)
        requires(cols(out) >= 3)
        requires(cols(out) <= 262144)
        requires(bg0 >= 0)
        requires(bg0 <= 255)
        requires(bg1 >= 0)
        requires(bg1 <= 255)
        requires(bg2 >= 0)
        requires(bg2 <= 255)
        requires(finite(inv_s0))
        requires(finite(inv_s1))
        requires(finite(inv_s2))
        requires(finite(b0))
        requires(finite(b1))
        requires(finite(b2))
        ensures(result >= 1)
        ih: i64 = dim0(src)
        iw: i64 = dim1(src)
        n_patches: i64 = rows(out)
        out_cols: i64 = cols(out)
        max_fy: i64 = (ih - 1) * 4096
        max_fx: i64 = (iw - 1) * 4096
        x0_lut: LocalArray[i32, 4096] = local_array(i32, 4096)
        wx_lut: LocalArray[i32, 4096] = local_array(i32, 4096)
        for ox_i in range(0, out_w):
            fx: i64 = ((2 * ox_i + 1) * iw * 2048) // out_w - 2048
            if fx < 0:
                fx = 0
            if fx > max_fx:
                fx = max_fx
            lx0: i64 = fx // 4096
            if lx0 < 0:
                lx0 = 0
            if lx0 >= iw:
                lx0 = iw - 1
            lwx: i64 = fx - lx0 * 4096
            if ox_i < 4096:
                x0_lut[ox_i] = i32(lx0)
                wx_lut[ox_i] = i32(lwx)
        for p in prange(0, n_patches):
            pr: i64 = p // grid_w
            pc: i64 = p - pr * grid_w
            if pr < 0:
                pr = 0
            if pr >= grid_h:
                pr = grid_h - 1
            if pc < 0:
                pc = 0
            if pc >= grid_w:
                pc = grid_w - 1
            oy_base: i64 = pr * patch_size
            ox_base: i64 = pc * patch_size
            for dy in range(0, patch_size):
                oy: i64 = oy_base + dy
                if oy < 0:
                    oy = 0
                if oy >= out_h:
                    oy = out_h - 1
                fy: i64 = ((2 * oy + 1) * ih * 2048) // out_h - 2048
                if fy < 0:
                    fy = 0
                if fy > max_fy:
                    fy = max_fy
                y0: i64 = fy // 4096
                if y0 < 0:
                    y0 = 0
                if y0 >= ih:
                    y0 = ih - 1
                y1: i64 = y0 + 1
                if y1 >= ih:
                    y1 = ih - 1
                wy: i64 = fy - y0 * 4096
                iwy: i64 = 4096 - wy
                row_off: i64 = dy * patch_size
                for dx in range(0, patch_size):
                    ox: i64 = ox_base + dx
                    if ox < 0:
                        ox = 0
                    if ox >= 4096:
                        ox = 4095
                    x0: i64 = i64(x0_lut[ox])
                    if x0 < 0:
                        x0 = 0
                    if x0 >= iw:
                        x0 = iw - 1
                    x1: i64 = x0 + 1
                    if x1 >= iw:
                        x1 = iw - 1
                    wx: i64 = i64(wx_lut[ox])
                    if wx < 0:
                        wx = 0
                    if wx > 4096:
                        wx = 4096
                    iwx: i64 = 4096 - wx
                    a00: i64 = i64(src[y0, x0, 3])
                    a01: i64 = i64(src[y0, x1, 3])
                    a10: i64 = i64(src[y1, x0, 3])
                    a11: i64 = i64(src[y1, x1, 3])
                    ia00: i64 = 255 - a00
                    ia01: i64 = 255 - a01
                    ia10: i64 = 255 - a10
                    ia11: i64 = 255 - a11
                    p00_0: i64 = (i64(src[y0, x0, 0]) * a00 + bg0 * ia00 + 127) // 255
                    p01_0: i64 = (i64(src[y0, x1, 0]) * a01 + bg0 * ia01 + 127) // 255
                    p10_0: i64 = (i64(src[y1, x0, 0]) * a10 + bg0 * ia10 + 127) // 255
                    p11_0: i64 = (i64(src[y1, x1, 0]) * a11 + bg0 * ia11 + 127) // 255
                    top0: i64 = p00_0 * iwx + p01_0 * wx
                    bot0: i64 = p10_0 * iwx + p11_0 * wx
                    v0: i64 = (top0 * iwy + bot0 * wy + 8388608) >> 24
                    if v0 < 0:
                        v0 = 0
                    if v0 > 255:
                        v0 = 255
                    p00_1: i64 = (i64(src[y0, x0, 1]) * a00 + bg1 * ia00 + 127) // 255
                    p01_1: i64 = (i64(src[y0, x1, 1]) * a01 + bg1 * ia01 + 127) // 255
                    p10_1: i64 = (i64(src[y1, x0, 1]) * a10 + bg1 * ia10 + 127) // 255
                    p11_1: i64 = (i64(src[y1, x1, 1]) * a11 + bg1 * ia11 + 127) // 255
                    top1: i64 = p00_1 * iwx + p01_1 * wx
                    bot1: i64 = p10_1 * iwx + p11_1 * wx
                    v1: i64 = (top1 * iwy + bot1 * wy + 8388608) >> 24
                    if v1 < 0:
                        v1 = 0
                    if v1 > 255:
                        v1 = 255
                    p00_2: i64 = (i64(src[y0, x0, 2]) * a00 + bg2 * ia00 + 127) // 255
                    p01_2: i64 = (i64(src[y0, x1, 2]) * a01 + bg2 * ia01 + 127) // 255
                    p10_2: i64 = (i64(src[y1, x0, 2]) * a10 + bg2 * ia10 + 127) // 255
                    p11_2: i64 = (i64(src[y1, x1, 2]) * a11 + bg2 * ia11 + 127) // 255
                    top2: i64 = p00_2 * iwx + p01_2 * wx
                    bot2: i64 = p10_2 * iwx + p11_2 * wx
                    v2: i64 = (top2 * iwy + bot2 * wy + 8388608) >> 24
                    if v2 < 0:
                        v2 = 0
                    if v2 > 255:
                        v2 = 255
                    c0: i64 = (row_off + dx) * 3
                    if c0 >= 0 and c0 + 2 < out_cols:
                        out[p, c0] = f32(v0) * inv_s0 + b0
                        out[p, c0 + 1] = f32(v1) * inv_s1 + b1
                        out[p, c0 + 2] = f32(v2) * inv_s2 + b2
        return n_patches

    return stdlib_rgba_composite_bilinear_patchify_norm_u8


def rgba_composite_bilinear_patchify_norm_u8(
    image_hwca: Any,
    out_h: int,
    out_w: int,
    patch_size: int,
    bg: PyTuple[int, int, int] = (255, 255, 255),
    mean: PyTuple[float, float, float] = (0.485, 0.456, 0.406),
    std: PyTuple[float, float, float] = (0.229, 0.224, 0.225),
    out: Optional[Any] = None,
) -> Any:
    """Single-pass fused RGBA composite + Q12 bilinear resize + patchify/normalize (0 intermediate buffers)."""
    if np is None:
        raise ImportError("rgba_composite_bilinear_patchify_norm_u8 requires numpy")
    oh = int(out_h)
    ow = int(out_w)
    ps = int(patch_size)
    if oh < 1 or ow < 1 or oh > 4096 or ow > 4096:
        raise ValueError(f"out_h={oh}, out_w={ow} must be in [1, 4096]")
    if ps < 1 or ps > 256:
        raise ValueError(f"patch_size must be in [1, 256], got {ps}")
    if oh % ps != 0 or ow % ps != 0:
        raise ValueError(f"output shape ({oh}, {ow}) must be divisible by patch_size={ps}")
    br, bg_g, bb = int(bg[0]), int(bg[1]), int(bg[2])
    if not (0 <= br <= 255 and 0 <= bg_g <= 255 and 0 <= bb <= 255):
        raise ValueError(f"bg channels must be in [0, 255], got {bg!r}")
    src = np.ascontiguousarray(image_hwca, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 4:
        raise ValueError(f"rgba_composite_bilinear_patchify_norm_u8 expects shape (H, W, 4), got {src.shape}")
    if src.shape[0] < 1 or src.shape[1] < 1 or src.shape[0] > 16384 or src.shape[1] > 16384:
        raise ValueError(f"source spatial dimensions must be in [1, 16384], got {src.shape[:2]}")
    m0, m1, m2 = float(mean[0]), float(mean[1]), float(mean[2])
    s0, s1, s2 = float(std[0]), float(std[1]), float(std[2])
    if any(not math.isfinite(v) or v == 0.0 for v in (s0, s1, s2)):
        raise ValueError(f"std entries must be finite and non-zero, got {std!r}")
    if any(not math.isfinite(v) for v in (m0, m1, m2)):
        raise ValueError(f"mean entries must be finite, got {mean!r}")
    inv_s0 = float(np.float32(1.0 / (255.0 * s0)))
    inv_s1 = float(np.float32(1.0 / (255.0 * s1)))
    inv_s2 = float(np.float32(1.0 / (255.0 * s2)))
    b0 = float(np.float32(-m0 / s0))
    b1 = float(np.float32(-m1 / s1))
    b2 = float(np.float32(-m2 / s2))
    grid_h = oh // ps
    grid_w = ow // ps
    out_shape = (grid_h * grid_w, ps * ps * 3)
    if out is None:
        out_arr = np.empty(out_shape, dtype=np.float32)
    else:
        out_arr = _validate_vision_out_f32(out, out_shape, "rgba_composite_bilinear_patchify_norm_u8")
    get_rgba_composite_bilinear_patchify_norm_u8()(
        src, out_arr, oh, ow, grid_h, grid_w, ps, br, bg_g, bb, inv_s0, inv_s1, inv_s2, b0, b1, b2
    )
    return out_arr


@lru_cache(maxsize=1)
def get_qwen_vl_bicubic_merge_patchify_norm_u8() -> Any:
    """Single-pass fused Catmull-Rom bicubic (a = -0.5) resize + norm + 2x2 merge + temporal pack.

    Output layout (standard Qwen2-VL / Qwen2.5-VL `pixel_values` flatten order):
      - Shape: `[grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size]`
      - Row order: `(mgr, mgc, br, bc)` where `mgr in [0, grid_h // merge_size)`,
        `mgc in [0, grid_w // merge_size)`, `br, bc in [0, merge_size)`.
      - Column order: `(ch, t, dy, dx)` where `ch in [0, 3)`,
        `t in [0, temporal_patch_size)` (single frame duplicated across `t`),
        `dy, dx in [0, patch_size)`.
    Zero intermediate resized RGB or float arrays.
    """

    @verified
    def stdlib_qwen_vl_bicubic_merge_patchify_norm_u8(
        src: Slice3D[u8],
        out: MutSlice2D[f32],
        out_h: i64,
        out_w: i64,
        grid_h: i64,
        grid_w: i64,
        patch_size: i64,
        merge_size: i64,
        temporal_patch_size: i64,
        inv_s0: f32,
        inv_s1: f32,
        inv_s2: f32,
        b0: f32,
        b1: f32,
        b2: f32,
    ) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 3)
        requires(dim0(src) <= 16384)
        requires(dim1(src) <= 16384)
        requires(out_h >= 1)
        requires(out_w >= 1)
        requires(out_h <= 4096)
        requires(out_w <= 4096)
        requires(grid_h >= 1)
        requires(grid_w >= 1)
        requires(grid_h <= 4096)
        requires(grid_w <= 4096)
        requires(patch_size >= 1)
        requires(patch_size <= 256)
        requires(merge_size >= 1)
        requires(merge_size <= 16)
        requires(temporal_patch_size >= 1)
        requires(temporal_patch_size <= 16)
        requires(out_h == grid_h * patch_size)
        requires(out_w == grid_w * patch_size)
        requires(rows(out) == grid_h * grid_w)
        requires(cols(out) >= 3)
        requires(cols(out) <= 1048576)
        requires(finite(inv_s0))
        requires(finite(inv_s1))
        requires(finite(inv_s2))
        requires(finite(b0))
        requires(finite(b1))
        requires(finite(b2))
        ensures(result >= 1)
        ih: i64 = dim0(src)
        iw: i64 = dim1(src)
        n_patches: i64 = rows(out)
        out_cols: i64 = cols(out)
        merge_area: i64 = merge_size * merge_size
        merge_grid_h: i64 = grid_h // merge_size
        merge_grid_w: i64 = grid_w // merge_size
        plane_stride: i64 = patch_size * patch_size
        ch_stride: i64 = temporal_patch_size * plane_stride
        scale_y: f64 = f64(ih) / f64(out_h)
        scale_x: f64 = f64(iw) / f64(out_w)
        zero_f: f64 = 0.0
        max_f: f64 = 255.0

        # Precompute horizontal Catmull-Rom base indices & fractional positions (32 KiB stack LUT)
        x_base_lut: LocalArray[i32, 4096] = local_array(i32, 4096)
        x_frac_lut: LocalArray[f32, 4096] = local_array(f32, 4096)
        for ox_i in range(0, out_w):
            cx_i: f64 = (f64(ox_i) + 0.5) * scale_x - 0.5
            ix_i: i64 = i64(cx_i)
            if ix_i < -16384:
                ix_i = -16384
            if ix_i > 16384:
                ix_i = 16384
            if cx_i < f64(ix_i):
                ix_i = ix_i - 1
            tx_i: f64 = cx_i - f64(ix_i)
            if tx_i < 0.0:
                tx_i = 0.0
            if tx_i > 1.0:
                tx_i = 1.0
            if ox_i < 4096:
                x_base_lut[ox_i] = i32(ix_i)
                x_frac_lut[ox_i] = f32(tx_i)

        for p in prange(0, n_patches):
            mp: i64 = p // merge_area
            if mp < 0:
                mp = 0
            if mp > n_patches:
                mp = n_patches
            inner: i64 = p - mp * merge_area
            if inner < 0:
                inner = 0
            if inner >= merge_area:
                inner = merge_area - 1
            br: i64 = inner // merge_size
            if br < 0:
                br = 0
            if br >= merge_size:
                br = merge_size - 1
            bc: i64 = inner - br * merge_size
            mgr: i64 = 0
            mgc: i64 = 0
            if merge_grid_w >= 1:
                mgr = mp // merge_grid_w
                mgc = mp - mgr * merge_grid_w
            if mgr < 0:
                mgr = 0
            if mgr >= merge_grid_h:
                mgr = merge_grid_h - 1
            if mgc < 0:
                mgc = 0
            if mgc >= merge_grid_w:
                mgc = merge_grid_w - 1
            pr: i64 = mgr * merge_size + br
            pc: i64 = mgc * merge_size + bc
            if pr < 0:
                pr = 0
            if pr >= grid_h:
                pr = grid_h - 1
            if pc < 0:
                pc = 0
            if pc >= grid_w:
                pc = grid_w - 1
            oy_base: i64 = pr * patch_size
            ox_base: i64 = pc * patch_size
            for dy in range(0, patch_size):
                oy: i64 = oy_base + dy
                if oy < 0:
                    oy = 0
                if oy >= out_h:
                    oy = out_h - 1
                cy: f64 = (f64(oy) + 0.5) * scale_y - 0.5
                iy: i64 = i64(cy)
                if iy < -16384:
                    iy = -16384
                if iy > 16384:
                    iy = 16384
                if cy < f64(iy):
                    iy = iy - 1
                ty: f64 = cy - f64(iy)
                if ty < 0.0:
                    ty = 0.0
                if ty > 1.0:
                    ty = 1.0
                # Catmull-Rom (a = -0.5) vertical cubic weights
                ty2: f64 = ty * ty
                ty3: f64 = ty2 * ty
                wy0: f64 = 0.5 * (2.0 * ty2 - ty3 - ty)
                wy1: f64 = 0.5 * (2.0 - 5.0 * ty2 + 3.0 * ty3)
                wy2: f64 = 0.5 * (ty + 4.0 * ty2 - 3.0 * ty3)
                wy3: f64 = 0.5 * (ty3 - ty2)
                sy0: i64 = iy - 1
                sy1: i64 = iy
                sy2: i64 = iy + 1
                sy3: i64 = iy + 2
                if sy0 < 0:
                    sy0 = 0
                if sy0 >= ih:
                    sy0 = ih - 1
                if sy1 < 0:
                    sy1 = 0
                if sy1 >= ih:
                    sy1 = ih - 1
                if sy2 < 0:
                    sy2 = 0
                if sy2 >= ih:
                    sy2 = ih - 1
                if sy3 < 0:
                    sy3 = 0
                if sy3 >= ih:
                    sy3 = ih - 1
                row_off: i64 = dy * patch_size
                for dx in range(0, patch_size):
                    ox: i64 = ox_base + dx
                    if ox < 0:
                        ox = 0
                    if ox >= 4096:
                        ox = 4095
                    ix: i64 = i64(x_base_lut[ox])
                    if ix < -16384:
                        ix = -16384
                    if ix > 16384:
                        ix = 16384
                    tx: f64 = f64(x_frac_lut[ox])
                    # Catmull-Rom (a = -0.5) horizontal cubic weights
                    tx2: f64 = tx * tx
                    tx3: f64 = tx2 * tx
                    wx0: f64 = 0.5 * (2.0 * tx2 - tx3 - tx)
                    wx1: f64 = 0.5 * (2.0 - 5.0 * tx2 + 3.0 * tx3)
                    wx2: f64 = 0.5 * (tx + 4.0 * tx2 - 3.0 * tx3)
                    wx3: f64 = 0.5 * (tx3 - tx2)
                    sx0: i64 = ix - 1
                    sx1: i64 = ix
                    sx2: i64 = ix + 1
                    sx3: i64 = ix + 2
                    if sx0 < 0:
                        sx0 = 0
                    if sx0 >= iw:
                        sx0 = iw - 1
                    if sx1 < 0:
                        sx1 = 0
                    if sx1 >= iw:
                        sx1 = iw - 1
                    if sx2 < 0:
                        sx2 = 0
                    if sx2 >= iw:
                        sx2 = iw - 1
                    if sx3 < 0:
                        sx3 = 0
                    if sx3 >= iw:
                        sx3 = iw - 1
                    # Separable 4x4 Catmull-Rom convolution directly from u8 RGB
                    r0: f64 = (
                        wx0 * f64(src[sy0, sx0, 0])
                        + wx1 * f64(src[sy0, sx1, 0])
                        + wx2 * f64(src[sy0, sx2, 0])
                        + wx3 * f64(src[sy0, sx3, 0])
                    )
                    r1: f64 = (
                        wx0 * f64(src[sy1, sx0, 0])
                        + wx1 * f64(src[sy1, sx1, 0])
                        + wx2 * f64(src[sy1, sx2, 0])
                        + wx3 * f64(src[sy1, sx3, 0])
                    )
                    r2: f64 = (
                        wx0 * f64(src[sy2, sx0, 0])
                        + wx1 * f64(src[sy2, sx1, 0])
                        + wx2 * f64(src[sy2, sx2, 0])
                        + wx3 * f64(src[sy2, sx3, 0])
                    )
                    r3: f64 = (
                        wx0 * f64(src[sy3, sx0, 0])
                        + wx1 * f64(src[sy3, sx1, 0])
                        + wx2 * f64(src[sy3, sx2, 0])
                        + wx3 * f64(src[sy3, sx3, 0])
                    )
                    vr: f64 = wy0 * r0 + wy1 * r1 + wy2 * r2 + wy3 * r3
                    if vr < zero_f:
                        vr = zero_f
                    if vr > max_f:
                        vr = max_f

                    g0: f64 = (
                        wx0 * f64(src[sy0, sx0, 1])
                        + wx1 * f64(src[sy0, sx1, 1])
                        + wx2 * f64(src[sy0, sx2, 1])
                        + wx3 * f64(src[sy0, sx3, 1])
                    )
                    g1: f64 = (
                        wx0 * f64(src[sy1, sx0, 1])
                        + wx1 * f64(src[sy1, sx1, 1])
                        + wx2 * f64(src[sy1, sx2, 1])
                        + wx3 * f64(src[sy1, sx3, 1])
                    )
                    g2: f64 = (
                        wx0 * f64(src[sy2, sx0, 1])
                        + wx1 * f64(src[sy2, sx1, 1])
                        + wx2 * f64(src[sy2, sx2, 1])
                        + wx3 * f64(src[sy2, sx3, 1])
                    )
                    g3: f64 = (
                        wx0 * f64(src[sy3, sx0, 1])
                        + wx1 * f64(src[sy3, sx1, 1])
                        + wx2 * f64(src[sy3, sx2, 1])
                        + wx3 * f64(src[sy3, sx3, 1])
                    )
                    vg: f64 = wy0 * g0 + wy1 * g1 + wy2 * g2 + wy3 * g3
                    if vg < zero_f:
                        vg = zero_f
                    if vg > max_f:
                        vg = max_f

                    bl0: f64 = (
                        wx0 * f64(src[sy0, sx0, 2])
                        + wx1 * f64(src[sy0, sx1, 2])
                        + wx2 * f64(src[sy0, sx2, 2])
                        + wx3 * f64(src[sy0, sx3, 2])
                    )
                    bl1: f64 = (
                        wx0 * f64(src[sy1, sx0, 2])
                        + wx1 * f64(src[sy1, sx1, 2])
                        + wx2 * f64(src[sy1, sx2, 2])
                        + wx3 * f64(src[sy1, sx3, 2])
                    )
                    bl2: f64 = (
                        wx0 * f64(src[sy2, sx0, 2])
                        + wx1 * f64(src[sy2, sx1, 2])
                        + wx2 * f64(src[sy2, sx2, 2])
                        + wx3 * f64(src[sy2, sx3, 2])
                    )
                    bl3: f64 = (
                        wx0 * f64(src[sy3, sx0, 2])
                        + wx1 * f64(src[sy3, sx1, 2])
                        + wx2 * f64(src[sy3, sx2, 2])
                        + wx3 * f64(src[sy3, sx3, 2])
                    )
                    vb: f64 = wy0 * bl0 + wy1 * bl1 + wy2 * bl2 + wy3 * bl3
                    if vb < zero_f:
                        vb = zero_f
                    if vb > max_f:
                        vb = max_f

                    nr: f32 = f32(vr) * inv_s0 + b0
                    ng: f32 = f32(vg) * inv_s1 + b1
                    nb: f32 = f32(vb) * inv_s2 + b2
                    pix_off: i64 = row_off + dx
                    for t in range(0, temporal_patch_size):
                        c_r: i64 = t * plane_stride + pix_off
                        c_g: i64 = ch_stride + c_r
                        c_b: i64 = ch_stride + c_g
                        if c_r >= 0 and c_r < out_cols and c_g >= 0 and c_g < out_cols and c_b >= 0 and c_b < out_cols:
                            out[p, c_r] = nr
                            out[p, c_g] = ng
                            out[p, c_b] = nb
        return n_patches

    return stdlib_qwen_vl_bicubic_merge_patchify_norm_u8


@lru_cache(maxsize=1)
def get_qwen_vl_merge_patchify_norm_u8() -> Any:
    """Single-pass `prange` RGB `u8` -> Qwen2-VL `(mgr, mgc, br, bc) x (ch, t, dy, dx)` normalized `f32` packer.

    Paired with Pillow-exact `bicubic_resize_u8` when `antialias=True` is requested on
    `qwen_vl_bicubic_merge_patchify_norm_u8` (zero NumPy 9D transpose/reshape allocations).
    """

    @verified
    def stdlib_qwen_vl_merge_patchify_norm_u8(
        src: Slice3D[u8],
        out: MutSlice2D[f32],
        grid_h: i64,
        grid_w: i64,
        patch_size: i64,
        merge_size: i64,
        temporal_patch_size: i64,
        inv_s0: f32,
        inv_s1: f32,
        inv_s2: f32,
        b0: f32,
        b1: f32,
        b2: f32,
    ) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 3)
        requires(dim0(src) <= 4096)
        requires(dim1(src) <= 4096)
        requires(grid_h >= 1)
        requires(grid_w >= 1)
        requires(grid_h <= 4096)
        requires(grid_w <= 4096)
        requires(patch_size >= 1)
        requires(patch_size <= 256)
        requires(merge_size >= 1)
        requires(merge_size <= 16)
        requires(temporal_patch_size >= 1)
        requires(temporal_patch_size <= 16)
        requires(dim0(src) == grid_h * patch_size)
        requires(dim1(src) == grid_w * patch_size)
        requires(rows(out) == grid_h * grid_w)
        requires(cols(out) >= 3)
        requires(cols(out) <= 1048576)
        requires(finite(inv_s0))
        requires(finite(inv_s1))
        requires(finite(inv_s2))
        requires(finite(b0))
        requires(finite(b1))
        requires(finite(b2))
        ensures(result >= 1)
        ih: i64 = dim0(src)
        iw: i64 = dim1(src)
        n_patches: i64 = rows(out)
        out_cols: i64 = cols(out)
        merge_area: i64 = merge_size * merge_size
        merge_grid_h: i64 = grid_h // merge_size
        merge_grid_w: i64 = grid_w // merge_size
        plane_stride: i64 = patch_size * patch_size
        ch_stride: i64 = temporal_patch_size * plane_stride
        for p in prange(0, n_patches):
            mp: i64 = p // merge_area
            if mp < 0:
                mp = 0
            if mp > n_patches:
                mp = n_patches
            inner: i64 = p - mp * merge_area
            if inner < 0:
                inner = 0
            if inner >= merge_area:
                inner = merge_area - 1
            br: i64 = inner // merge_size
            if br < 0:
                br = 0
            if br >= merge_size:
                br = merge_size - 1
            bc: i64 = inner - br * merge_size
            mgr: i64 = 0
            mgc: i64 = 0
            if merge_grid_w >= 1:
                mgr = mp // merge_grid_w
                mgc = mp - mgr * merge_grid_w
            if mgr < 0:
                mgr = 0
            if mgr >= merge_grid_h:
                mgr = merge_grid_h - 1
            if mgc < 0:
                mgc = 0
            if mgc >= merge_grid_w:
                mgc = merge_grid_w - 1
            pr: i64 = mgr * merge_size + br
            pc: i64 = mgc * merge_size + bc
            if pr < 0:
                pr = 0
            if pr >= grid_h:
                pr = grid_h - 1
            if pc < 0:
                pc = 0
            if pc >= grid_w:
                pc = grid_w - 1
            oy_base: i64 = pr * patch_size
            ox_base: i64 = pc * patch_size
            for dy in range(0, patch_size):
                oy: i64 = oy_base + dy
                if oy < 0:
                    oy = 0
                if oy >= ih:
                    oy = ih - 1
                row_off: i64 = dy * patch_size
                for dx in range(0, patch_size):
                    ox: i64 = ox_base + dx
                    if ox < 0:
                        ox = 0
                    if ox >= iw:
                        ox = iw - 1
                    nr: f32 = f32(src[oy, ox, 0]) * inv_s0 + b0
                    ng: f32 = f32(src[oy, ox, 1]) * inv_s1 + b1
                    nb: f32 = f32(src[oy, ox, 2]) * inv_s2 + b2
                    pix_off: i64 = row_off + dx
                    for t in range(0, temporal_patch_size):
                        c_r: i64 = t * plane_stride + pix_off
                        c_g: i64 = ch_stride + c_r
                        c_b: i64 = ch_stride + c_g
                        if c_r >= 0 and c_r < out_cols and c_g >= 0 and c_g < out_cols and c_b >= 0 and c_b < out_cols:
                            out[p, c_r] = nr
                            out[p, c_g] = ng
                            out[p, c_b] = nb
        return n_patches

    return stdlib_qwen_vl_merge_patchify_norm_u8


def qwen_vl_bicubic_merge_patchify_norm_u8(
    image_hwc: Any,
    out_h: int,
    out_w: int,
    patch_size: int = 14,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
    mean: PyTuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073),
    std: PyTuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711),
    out: Optional[Any] = None,
    *,
    antialias: bool = False,
) -> Any:
    """Fused Catmull-Rom / Pillow-exact antialiased bicubic resize + norm + 2x2 merge + temporal pack.

    Output shape is `[grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size]`
    matching `Qwen2VLImageProcessor` / `Qwen2_5_VLImageProcessor` flatten layout:
      - rows ordered by `(mgr, mgc, br, bc)` (`merge_size x merge_size` spatial merge blocks)
      - cols ordered by `(ch, t, dy, dx)` (CHW with single frame duplicated across `t`).

    Modes:
      - `antialias=False` (default): single-pass zero-intermediate 4x4 Catmull-Rom (`a = -0.5`).
      - `antialias=True`: Pillow-exact Keys cubic antialiased downscale (`bicubic_resize_u8`) +
        fused verified `prange` Qwen2-VL merge/patchify/norm (0-bit exact with `PIL.Image.Resampling.BICUBIC`,
        recommended for OCR / dense small-text VLM workloads).
    """
    if np is None:
        raise ImportError("qwen_vl_bicubic_merge_patchify_norm_u8 requires numpy")
    oh = int(out_h)
    ow = int(out_w)
    ps = int(patch_size)
    ms = int(merge_size)
    tp = int(temporal_patch_size)
    if oh < 1 or ow < 1 or oh > 4096 or ow > 4096:
        raise ValueError(f"out_h={oh}, out_w={ow} must be in [1, 4096]")
    if ps < 1 or ps > 256:
        raise ValueError(f"patch_size must be in [1, 256], got {ps}")
    if ms < 1 or ms > 16:
        raise ValueError(f"merge_size must be in [1, 16], got {ms}")
    if tp < 1 or tp > 16:
        raise ValueError(f"temporal_patch_size must be in [1, 16], got {tp}")
    if 3 * tp * ps * ps > 1048576:
        raise ValueError(
            f"patch feature width 3 * temporal_patch_size * patch_size^2 = {3 * tp * ps * ps} exceeds max 1048576"
        )
    if oh % ps != 0 or ow % ps != 0:
        raise ValueError(f"output shape ({oh}, {ow}) must be divisible by patch_size={ps}")
    grid_h = oh // ps
    grid_w = ow // ps
    if grid_h % ms != 0 or grid_w % ms != 0:
        raise ValueError(
            f"patch grid ({grid_h}, {grid_w}) must be divisible by merge_size={ms}"
        )
    src = np.ascontiguousarray(image_hwc, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 3:
        raise ValueError(
            f"qwen_vl_bicubic_merge_patchify_norm_u8 expects shape (H, W, 3), got {src.shape}"
        )
    if src.shape[0] < 1 or src.shape[1] < 1 or src.shape[0] > 16384 or src.shape[1] > 16384:
        raise ValueError(f"source spatial dimensions must be in [1, 16384], got {src.shape[:2]}")
    m0, m1, m2 = float(mean[0]), float(mean[1]), float(mean[2])
    s0, s1, s2 = float(std[0]), float(std[1]), float(std[2])
    if any(not math.isfinite(v) or v == 0.0 for v in (s0, s1, s2)):
        raise ValueError(f"std entries must be finite and non-zero, got {std!r}")
    if any(not math.isfinite(v) for v in (m0, m1, m2)):
        raise ValueError(f"mean entries must be finite, got {mean!r}")
    inv_s0 = float(np.float32(1.0 / (255.0 * s0)))
    inv_s1 = float(np.float32(1.0 / (255.0 * s1)))
    inv_s2 = float(np.float32(1.0 / (255.0 * s2)))
    b0 = float(np.float32(-m0 / s0))
    b1 = float(np.float32(-m1 / s1))
    b2 = float(np.float32(-m2 / s2))
    out_shape = (grid_h * grid_w, 3 * tp * ps * ps)
    if out is None:
        out_arr = np.empty(out_shape, dtype=np.float32)
    else:
        out_arr = _validate_vision_out_f32(out, out_shape, "qwen_vl_bicubic_merge_patchify_norm_u8")
    if antialias:
        resized = src if (src.shape[0] == oh and src.shape[1] == ow) else bicubic_resize_u8(src, oh, ow)
        get_qwen_vl_merge_patchify_norm_u8()(
            resized, out_arr, grid_h, grid_w, ps, ms, tp, inv_s0, inv_s1, inv_s2, b0, b1, b2
        )
    else:
        get_qwen_vl_bicubic_merge_patchify_norm_u8()(
            src, out_arr, oh, ow, grid_h, grid_w, ps, ms, tp, inv_s0, inv_s1, inv_s2, b0, b1, b2
        )
    return out_arr


@lru_cache(maxsize=1)
def get_nv12_bilinear_patchify_norm_u8() -> Any:
    """Single-pass fused semi-planar NV12 -> BT.709/BT.601 RGB -> Q12 bilinear -> patchify+norm `f32`.

    Reads directly from `y_plane: Slice2D[u8] [ih, iw]` and interleaved
    `uv_plane: Slice2D[u8] [ih // 2, iw]` with zero intermediate RGB buffer.
    `color_space`: `0` for BT.709 (limited range), `1` for BT.601 (limited range).
    """

    @verified
    def stdlib_nv12_bilinear_patchify_norm_u8(
        y_plane: Slice2D[u8],
        uv_plane: Slice2D[u8],
        out: MutSlice2D[f32],
        out_h: i64,
        out_w: i64,
        grid_h: i64,
        grid_w: i64,
        patch_size: i64,
        color_space: i64,
        inv_s0: f32,
        inv_s1: f32,
        inv_s2: f32,
        b0: f32,
        b1: f32,
        b2: f32,
    ) -> i64:
        requires(rows(y_plane) >= 2)
        requires(cols(y_plane) >= 2)
        requires(rows(y_plane) <= 16384)
        requires(cols(y_plane) <= 16384)
        requires(rows(uv_plane) >= 1)
        requires(cols(uv_plane) >= 2)
        requires(rows(uv_plane) <= 8192)
        requires(cols(uv_plane) <= 16384)
        requires(out_h >= 1)
        requires(out_w >= 1)
        requires(out_h <= 4096)
        requires(out_w <= 4096)
        requires(grid_h >= 1)
        requires(grid_w >= 1)
        requires(grid_h <= 4096)
        requires(grid_w <= 4096)
        requires(patch_size >= 1)
        requires(patch_size <= 256)
        requires(color_space >= 0)
        requires(color_space <= 1)
        requires(out_h == grid_h * patch_size)
        requires(out_w == grid_w * patch_size)
        requires(rows(out) == grid_h * grid_w)
        requires(cols(out) >= 3)
        requires(cols(out) <= 262144)
        requires(finite(inv_s0))
        requires(finite(inv_s1))
        requires(finite(inv_s2))
        requires(finite(b0))
        requires(finite(b1))
        requires(finite(b2))
        ensures(result >= 1)
        ih: i64 = rows(y_plane)
        iw: i64 = cols(y_plane)
        uv_h: i64 = rows(uv_plane)
        uv_w: i64 = cols(uv_plane)
        n_patches: i64 = rows(out)
        out_cols: i64 = cols(out)
        # Integer Q8 limited-range YUV -> RGB coefficients
        # BT.709 (default): R = (298*c + 459*e + 128)>>8, G = (298*c - 55*d - 136*e + 128)>>8, B = (298*c + 541*d + 128)>>8
        # BT.601 (code 1):  R = (298*c + 409*e + 128)>>8, G = (298*c - 100*d - 208*e + 128)>>8, B = (298*c + 516*d + 128)>>8
        c_rv: i64 = 459
        c_gu: i64 = 55
        c_gv: i64 = 136
        c_bu: i64 = 541
        if color_space == 1:
            c_rv = 409
            c_gu = 100
            c_gv = 208
            c_bu = 516

        max_fy: i64 = (ih - 1) * 4096
        max_fx: i64 = (iw - 1) * 4096
        x0_lut: LocalArray[i32, 4096] = local_array(i32, 4096)
        wx_lut: LocalArray[i32, 4096] = local_array(i32, 4096)
        for ox_i in range(0, out_w):
            fx: i64 = ((2 * ox_i + 1) * iw * 2048) // out_w - 2048
            if fx < 0:
                fx = 0
            if fx > max_fx:
                fx = max_fx
            lx0: i64 = fx // 4096
            if lx0 < 0:
                lx0 = 0
            if lx0 >= iw:
                lx0 = iw - 1
            lwx: i64 = fx - lx0 * 4096
            if ox_i < 4096:
                x0_lut[ox_i] = i32(lx0)
                wx_lut[ox_i] = i32(lwx)

        for p in prange(0, n_patches):
            pr: i64 = p // grid_w
            pc: i64 = p - pr * grid_w
            if pr < 0:
                pr = 0
            if pr >= grid_h:
                pr = grid_h - 1
            if pc < 0:
                pc = 0
            if pc >= grid_w:
                pc = grid_w - 1
            oy_base: i64 = pr * patch_size
            ox_base: i64 = pc * patch_size
            for dy in range(0, patch_size):
                oy: i64 = oy_base + dy
                if oy < 0:
                    oy = 0
                if oy >= out_h:
                    oy = out_h - 1
                fy: i64 = ((2 * oy + 1) * ih * 2048) // out_h - 2048
                if fy < 0:
                    fy = 0
                if fy > max_fy:
                    fy = max_fy
                y0: i64 = fy // 4096
                if y0 < 0:
                    y0 = 0
                if y0 >= ih:
                    y0 = ih - 1
                y1: i64 = y0 + 1
                if y1 >= ih:
                    y1 = ih - 1
                wy: i64 = fy - y0 * 4096
                iwy: i64 = 4096 - wy
                uvy0: i64 = y0 // 2
                if uvy0 < 0:
                    uvy0 = 0
                if uvy0 >= uv_h:
                    uvy0 = uv_h - 1
                uvy1: i64 = y1 // 2
                if uvy1 < 0:
                    uvy1 = 0
                if uvy1 >= uv_h:
                    uvy1 = uv_h - 1
                row_off: i64 = dy * patch_size
                for dx in range(0, patch_size):
                    ox: i64 = ox_base + dx
                    if ox < 0:
                        ox = 0
                    if ox >= 4096:
                        ox = 4095
                    x0: i64 = i64(x0_lut[ox])
                    if x0 < 0:
                        x0 = 0
                    if x0 >= iw:
                        x0 = iw - 1
                    x1: i64 = x0 + 1
                    if x1 >= iw:
                        x1 = iw - 1
                    wx: i64 = i64(wx_lut[ox])
                    if wx < 0:
                        wx = 0
                    if wx > 4096:
                        wx = 4096
                    iwx: i64 = 4096 - wx
                    uvx0: i64 = (x0 // 2) * 2
                    if uvx0 < 0:
                        uvx0 = 0
                    if uvx0 > uv_w - 2:
                        uvx0 = uv_w - 2
                    uvx1: i64 = (x1 // 2) * 2
                    if uvx1 < 0:
                        uvx1 = 0
                    if uvx1 > uv_w - 2:
                        uvx1 = uv_w - 2

                    # Sample and convert (y0, x0)
                    cy00: i64 = i64(y_plane[y0, x0]) - 16
                    du00: i64 = i64(uv_plane[uvy0, uvx0]) - 128
                    dv00: i64 = i64(uv_plane[uvy0, uvx0 + 1]) - 128
                    yb00: i64 = 298 * cy00 + 128
                    r00: i64 = (yb00 + c_rv * dv00) >> 8
                    g00: i64 = (yb00 - c_gu * du00 - c_gv * dv00) >> 8
                    b00: i64 = (yb00 + c_bu * du00) >> 8
                    if r00 < 0:
                        r00 = 0
                    if r00 > 255:
                        r00 = 255
                    if g00 < 0:
                        g00 = 0
                    if g00 > 255:
                        g00 = 255
                    if b00 < 0:
                        b00 = 0
                    if b00 > 255:
                        b00 = 255

                    # Sample and convert (y0, x1)
                    cy01: i64 = i64(y_plane[y0, x1]) - 16
                    du01: i64 = i64(uv_plane[uvy0, uvx1]) - 128
                    dv01: i64 = i64(uv_plane[uvy0, uvx1 + 1]) - 128
                    yb01: i64 = 298 * cy01 + 128
                    r01: i64 = (yb01 + c_rv * dv01) >> 8
                    g01: i64 = (yb01 - c_gu * du01 - c_gv * dv01) >> 8
                    b01: i64 = (yb01 + c_bu * du01) >> 8
                    if r01 < 0:
                        r01 = 0
                    if r01 > 255:
                        r01 = 255
                    if g01 < 0:
                        g01 = 0
                    if g01 > 255:
                        g01 = 255
                    if b01 < 0:
                        b01 = 0
                    if b01 > 255:
                        b01 = 255

                    # Sample and convert (y1, x0)
                    cy10: i64 = i64(y_plane[y1, x0]) - 16
                    du10: i64 = i64(uv_plane[uvy1, uvx0]) - 128
                    dv10: i64 = i64(uv_plane[uvy1, uvx0 + 1]) - 128
                    yb10: i64 = 298 * cy10 + 128
                    r10: i64 = (yb10 + c_rv * dv10) >> 8
                    g10: i64 = (yb10 - c_gu * du10 - c_gv * dv10) >> 8
                    b10: i64 = (yb10 + c_bu * du10) >> 8
                    if r10 < 0:
                        r10 = 0
                    if r10 > 255:
                        r10 = 255
                    if g10 < 0:
                        g10 = 0
                    if g10 > 255:
                        g10 = 255
                    if b10 < 0:
                        b10 = 0
                    if b10 > 255:
                        b10 = 255

                    # Sample and convert (y1, x1)
                    cy11: i64 = i64(y_plane[y1, x1]) - 16
                    du11: i64 = i64(uv_plane[uvy1, uvx1]) - 128
                    dv11: i64 = i64(uv_plane[uvy1, uvx1 + 1]) - 128
                    yb11: i64 = 298 * cy11 + 128
                    r11: i64 = (yb11 + c_rv * dv11) >> 8
                    g11: i64 = (yb11 - c_gu * du11 - c_gv * dv11) >> 8
                    b11: i64 = (yb11 + c_bu * du11) >> 8
                    if r11 < 0:
                        r11 = 0
                    if r11 > 255:
                        r11 = 255
                    if g11 < 0:
                        g11 = 0
                    if g11 > 255:
                        g11 = 255
                    if b11 < 0:
                        b11 = 0
                    if b11 > 255:
                        b11 = 255

                    # Q12 bilinear interpolation
                    top_r: i64 = r00 * iwx + r01 * wx
                    bot_r: i64 = r10 * iwx + r11 * wx
                    vr: i64 = (top_r * iwy + bot_r * wy + 8388608) >> 24
                    if vr < 0:
                        vr = 0
                    if vr > 255:
                        vr = 255

                    top_g: i64 = g00 * iwx + g01 * wx
                    bot_g: i64 = g10 * iwx + g11 * wx
                    vg: i64 = (top_g * iwy + bot_g * wy + 8388608) >> 24
                    if vg < 0:
                        vg = 0
                    if vg > 255:
                        vg = 255

                    top_b: i64 = b00 * iwx + b01 * wx
                    bot_b: i64 = b10 * iwx + b11 * wx
                    vb: i64 = (top_b * iwy + bot_b * wy + 8388608) >> 24
                    if vb < 0:
                        vb = 0
                    if vb > 255:
                        vb = 255

                    c0: i64 = (row_off + dx) * 3
                    if c0 >= 0 and c0 + 2 < out_cols:
                        out[p, c0] = f32(vr) * inv_s0 + b0
                        out[p, c0 + 1] = f32(vg) * inv_s1 + b1
                        out[p, c0 + 2] = f32(vb) * inv_s2 + b2
        return n_patches

    return stdlib_nv12_bilinear_patchify_norm_u8


def nv12_bilinear_patchify_norm_u8(
    y_plane: Any,
    uv_plane: Any,
    out_h: int,
    out_w: int,
    patch_size: int = 16,
    color_space: str = "bt709",
    mean: PyTuple[float, float, float] = (0.485, 0.456, 0.406),
    std: PyTuple[float, float, float] = (0.229, 0.224, 0.225),
    out: Optional[Any] = None,
) -> Any:
    """Single-pass fused NV12 -> BT.709/BT.601 RGB -> Q12 bilinear -> patchify/normalize (0 intermediates)."""
    if np is None:
        raise ImportError("nv12_bilinear_patchify_norm_u8 requires numpy")
    oh = int(out_h)
    ow = int(out_w)
    ps = int(patch_size)
    if oh < 1 or ow < 1 or oh > 4096 or ow > 4096:
        raise ValueError(f"out_h={oh}, out_w={ow} must be in [1, 4096]")
    if ps < 1 or ps > 256:
        raise ValueError(f"patch_size must be in [1, 256], got {ps}")
    if oh % ps != 0 or ow % ps != 0:
        raise ValueError(f"output shape ({oh}, {ow}) must be divisible by patch_size={ps}")
    cs_norm = str(color_space).lower()
    if cs_norm == "bt709":
        cs_code = 0
    elif cs_norm == "bt601":
        cs_code = 1
    else:
        raise ValueError(f"color_space must be 'bt709' or 'bt601', got {color_space!r}")
    yp = np.ascontiguousarray(y_plane, dtype=np.uint8)
    uvp = np.ascontiguousarray(uv_plane, dtype=np.uint8)
    if yp.ndim != 2 or yp.shape[0] < 2 or yp.shape[1] < 2 or yp.shape[0] > 16384 or yp.shape[1] > 16384:
        raise ValueError(f"y_plane must have 2D shape (2<=H<=16384, 2<=W<=16384), got {yp.shape}")
    if yp.shape[0] % 2 != 0 or yp.shape[1] % 2 != 0:
        raise ValueError(f"NV12 y_plane dimensions must be even, got {yp.shape}")
    if uvp.ndim != 2 or uvp.shape[0] != yp.shape[0] // 2 or uvp.shape[1] != yp.shape[1]:
        raise ValueError(
            f"uv_plane must have shape ({yp.shape[0] // 2}, {yp.shape[1]}), got {uvp.shape}"
        )
    m0, m1, m2 = float(mean[0]), float(mean[1]), float(mean[2])
    s0, s1, s2 = float(std[0]), float(std[1]), float(std[2])
    if any(not math.isfinite(v) or v == 0.0 for v in (s0, s1, s2)):
        raise ValueError(f"std entries must be finite and non-zero, got {std!r}")
    if any(not math.isfinite(v) for v in (m0, m1, m2)):
        raise ValueError(f"mean entries must be finite, got {mean!r}")
    inv_s0 = float(np.float32(1.0 / (255.0 * s0)))
    inv_s1 = float(np.float32(1.0 / (255.0 * s1)))
    inv_s2 = float(np.float32(1.0 / (255.0 * s2)))
    b0 = float(np.float32(-m0 / s0))
    b1 = float(np.float32(-m1 / s1))
    b2 = float(np.float32(-m2 / s2))
    grid_h = oh // ps
    grid_w = ow // ps
    out_shape = (grid_h * grid_w, ps * ps * 3)
    if out is None:
        out_arr = np.empty(out_shape, dtype=np.float32)
    else:
        out_arr = _validate_vision_out_f32(out, out_shape, "nv12_bilinear_patchify_norm_u8")
    get_nv12_bilinear_patchify_norm_u8()(
        yp, uvp, out_arr, oh, ow, grid_h, grid_w, ps, cs_code, inv_s0, inv_s1, inv_s2, b0, b1, b2
    )
    return out_arr


@lru_cache(maxsize=1)
def get_exif_lanczos_multicrop_norm_f32() -> Any:
    """Two-pass separable `prange` multi-tile cropper fusing 8-way EXIF + Lanczos-3 + CHW norm.

    Fuses EXIF orientation tags 1..8 directly into Pass 1 with contiguous stride-3 reads from
    `src` for all 8 orientations (zero full-frame rotation copy, zero inner EXIF branches).
    Uses a caller-allocated scratch buffer `tmp: MutSlice3D[f32]` shaped
    `[n_tiles, tmp_h, tile_w * 3]` (orientations 1..4) or `[n_tiles, tmp_h, tile_h * 3]`
    (orientations 5..8), keeping `for t in prange(0, n_tiles)` completely lock-free across cores.
    Writes normalized CHW float32 tiles directly into `out: MutSlice3D[f32]` shaped
    `[n_tiles, 3, tile_h * tile_w]` (zero-copy view as `[n_tiles, 3, tile_h, tile_w]`).
    """

    @verified
    def stdlib_exif_lanczos_multicrop_norm_f32(
        src: Slice3D[u8],
        crop_boxes: Slice2D[i32],
        tmp: MutSlice3D[f32],
        out: MutSlice3D[f32],
        tile_h: i64,
        tile_w: i64,
        exif_orientation: i64,
        inv_s0: f32,
        inv_s1: f32,
        inv_s2: f32,
        b0: f32,
        b1: f32,
        b2: f32,
    ) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 3)
        requires(dim0(src) <= 16384)
        requires(dim1(src) <= 16384)
        requires(rows(crop_boxes) >= 1)
        requires(cols(crop_boxes) == 4)
        requires(rows(crop_boxes) <= 4096)
        requires(tile_h >= 1)
        requires(tile_w >= 1)
        requires(tile_h <= 4096)
        requires(tile_w <= 4096)
        requires(exif_orientation >= 1)
        requires(exif_orientation <= 8)
        requires(dim0(tmp) == rows(crop_boxes))
        requires(dim1(tmp) >= 1)
        requires(dim1(tmp) <= 16384)
        requires(dim2(tmp) >= 3)
        requires(dim2(tmp) <= 12288)
        requires(dim0(out) == rows(crop_boxes))
        requires(dim1(out) == 3)
        requires(dim2(out) == tile_h * tile_w)
        requires(finite(inv_s0))
        requires(finite(inv_s1))
        requires(finite(inv_s2))
        requires(finite(b0))
        requires(finite(b1))
        requires(finite(b2))
        ensures(result >= 1)
        raw_h: i64 = dim0(src)
        raw_w: i64 = dim1(src)
        n_tiles: i64 = rows(crop_boxes)
        tmp_h: i64 = dim1(tmp)
        tmp_w3: i64 = dim2(tmp)
        plane_sz: i64 = dim2(out)
        ori_h: i64 = raw_h
        ori_w: i64 = raw_w
        if exif_orientation >= 5:
            ori_h = raw_w
            ori_w = raw_h

        flip_x: i64 = 0
        flip_y: i64 = 0
        if exif_orientation <= 4:
            if exif_orientation == 2 or exif_orientation == 3:
                flip_x = 1
            if exif_orientation == 3 or exif_orientation == 4:
                flip_y = 1
        else:
            if exif_orientation == 6 or exif_orientation == 7:
                flip_x = 1
            if exif_orientation == 7 or exif_orientation == 8:
                flip_y = 1

        # Precompute 3073-entry Lanczos-3 LUT on [0.0, 3.0] (1024 samples/unit)
        lut: LocalArray[f32, 3073] = local_array(f32, 3073)
        lut[0] = f32(1.0)
        pi: f64 = 3.141592653589793
        for idx in range(1, 3072):
            xv: f64 = f64(idx) / 1024.0
            px: f64 = pi * xv
            px3: f64 = px / 3.0
            lut[idx] = f32((sin(px) / px) * (sin(px3) / px3))
        lut[3072] = f32(0.0)

        for t in prange(0, n_tiles):
            by0: i64 = i64(crop_boxes[t, 0])
            bx0: i64 = i64(crop_boxes[t, 1])
            by1: i64 = i64(crop_boxes[t, 2])
            bx1: i64 = i64(crop_boxes[t, 3])
            if by0 < 0:
                by0 = 0
            if by0 >= ori_h:
                by0 = ori_h - 1
            if by1 <= by0:
                by1 = by0 + 1
            if by1 > ori_h:
                by1 = ori_h
            if bx0 < 0:
                bx0 = 0
            if bx0 >= ori_w:
                bx0 = ori_w - 1
            if bx1 <= bx0:
                bx1 = bx0 + 1
            if bx1 > ori_w:
                bx1 = ori_w

            scale_y: f64 = f64(by1 - by0) / f64(tile_h)
            scale_x: f64 = f64(bx1 - bx0) / f64(tile_w)
            fscale_y: f64 = 1.0
            if scale_y > 1.0:
                fscale_y = scale_y
            fscale_x: f64 = 1.0
            if scale_x > 1.0:
                fscale_x = scale_x
            inv_fs_y: f32 = f32(1.0 / fscale_y)
            inv_fs_x: f32 = f32(1.0 / fscale_x)
            support_y: f64 = 3.0 * fscale_y
            support_x: f64 = 3.0 * fscale_x

            # Thread-private 1D weight tables (~112 KiB total, musl/macOS stack-safe; fallback if > 16384)
            p1_start: LocalArray[i32, 4096] = local_array(i32, 4096)
            p1_cnt: LocalArray[i32, 4096] = local_array(i32, 4096)
            p1_w: LocalArray[f32, 16384] = local_array(f32, 16384)
            p2_w_row: LocalArray[f32, 4096] = local_array(f32, 4096)

            # Unify Pass 1 axis across all 8 EXIF orientations so raw src reads are contiguous
            # Strictly clamp Lanczos support to each crop box [p1_box0, p1_box1) x [outer_box0, outer_box1)
            # matching PIL `img.crop(box).resize((tile_w, tile_h), LANCZOS)` (zero cross-crop pixel bleed).
            p1_out: i64 = tile_w
            p1_box0: i64 = bx0
            p1_box1: i64 = bx1
            p1_scale: f64 = scale_x
            p1_inv_fs: f32 = inv_fs_x
            p1_support: f64 = support_x
            flip_p1: i64 = flip_x

            outer_box0: i64 = by0
            outer_box1: i64 = by1
            flip_outer: i64 = flip_y

            if exif_orientation >= 5:
                p1_out = tile_h
                p1_box0 = by0
                p1_box1 = by1
                p1_scale = scale_y
                p1_inv_fs = inv_fs_y
                p1_support = support_y
                flip_p1 = flip_y

                outer_box0 = bx0
                outer_box1 = bx1
                flip_outer = flip_x

            outer_lo: i64 = outer_box0
            outer_hi: i64 = outer_box1 - 1
            if outer_lo < 0:
                outer_lo = 0
            if outer_lo >= raw_h:
                outer_lo = raw_h - 1
            if outer_hi < outer_lo:
                outer_hi = outer_lo
            if outer_hi >= raw_h:
                outer_hi = raw_h - 1
            outer_span: i64 = outer_hi - outer_lo + 1
            if outer_span > tmp_h:
                outer_span = tmp_h

            p1_crop_len: i64 = p1_box1 - p1_box0
            if p1_crop_len < 1:
                p1_crop_len = 1
            p1_stride: i64 = i64(2.0 * p1_support + 4.0)
            if p1_stride < 1:
                p1_stride = 1
            if p1_stride > p1_crop_len:
                p1_stride = p1_crop_len

            if p1_out * p1_stride <= 16384 and p1_out <= 4096:
                # Precompute normalized 1D Pass-1 Lanczos-3 weights once per tile (flip baked in)
                for out_i in range(0, p1_out):
                    c1: f64 = f64(p1_box0) + (f64(out_i) + 0.5) * p1_scale - 0.5
                    c1_32: f32 = f32(c1)
                    l1: i64 = i64(c1 - p1_support - 1.0)
                    if l1 < p1_box0:
                        l1 = p1_box0
                    if l1 >= p1_box1:
                        l1 = p1_box1 - 1
                    r1: i64 = i64(c1 + p1_support + 1.0)
                    if r1 < l1:
                        r1 = l1
                    if r1 >= p1_box1:
                        r1 = p1_box1 - 1
                    cnt1: i64 = r1 - l1 + 1
                    if cnt1 > p1_stride:
                        cnt1 = p1_stride
                        r1 = l1 + cnt1 - 1
                    w_base: i64 = out_i * p1_stride
                    w_sum1: f32 = f32(0.0)
                    for k in range(0, cnt1):
                        kk: i64 = l1 + k
                        dx1: f32 = (f32(kk) - c1_32) * p1_inv_fs
                        if dx1 < f32(0.0):
                            dx1 = f32(0.0) - dx1
                        wt1: f32 = f32(0.0)
                        if dx1 < f32(3.0):
                            lpos1: f32 = dx1 * f32(1024.0)
                            li1: i64 = i64(lpos1)
                            if li1 < 0:
                                li1 = 0
                            if li1 > 3071:
                                li1 = 3071
                            lfrac1: f32 = lpos1 - f32(li1)
                            lv1: f32 = lut[li1]
                            wt1 = lv1 + lfrac1 * (lut[li1 + 1] - lv1)
                        w_sum1 = w_sum1 + wt1
                        dst_k: i64 = k
                        if flip_p1 == 1:
                            dst_k = cnt1 - 1 - k
                        w_idx: i64 = w_base + dst_k
                        if w_idx < 0:
                            w_idx = 0
                        if w_idx >= 16384:
                            w_idx = 16383
                        p1_w[w_idx] = wt1
                    if w_sum1 > f32(1e-12):
                        inv_w1: f32 = f32(1.0) / w_sum1
                        for k in range(0, cnt1):
                            w_idx2: i64 = w_base + k
                            if w_idx2 < 0:
                                w_idx2 = 0
                            if w_idx2 >= 16384:
                                w_idx2 = 16383
                            p1_w[w_idx2] = p1_w[w_idx2] * inv_w1
                        rx0_val: i64 = l1
                        if flip_p1 == 1:
                            rx0_val = raw_w - 1 - r1
                        p1_start[out_i] = i32(rx0_val)
                        p1_cnt[out_i] = i32(cnt1)
                    else:
                        frx_val: i64 = l1
                        if flip_p1 == 1:
                            frx_val = raw_w - 1 - l1
                        if frx_val < 0:
                            frx_val = 0
                        if frx_val >= raw_w:
                            frx_val = raw_w - 1
                        p1_start[out_i] = i32(frx_val)
                        p1_cnt[out_i] = i32(1)
                        if w_base >= 0 and w_base < 16384:
                            p1_w[w_base] = f32(1.0)

                # Pass 1: pure dot-product loop, strictly forward-contiguous reads & writes
                for row_idx in range(0, outer_span):
                    outer_k: i64 = outer_lo + row_idx
                    ry: i64 = outer_k
                    if flip_outer == 1:
                        ry = raw_h - 1 - outer_k
                    if ry < 0:
                        ry = 0
                    if ry >= raw_h:
                        ry = raw_h - 1
                    for out_i in range(0, p1_out):
                        rx0: i64 = i64(p1_start[out_i])
                        cnt: i64 = i64(p1_cnt[out_i])
                        w_base: i64 = out_i * p1_stride
                        r_acc: f32 = f32(0.0)
                        g_acc: f32 = f32(0.0)
                        b_acc: f32 = f32(0.0)
                        if (
                            rx0 >= 0
                            and cnt >= 1
                            and rx0 + cnt <= raw_w
                            and w_base >= 0
                            and w_base + cnt <= 16384
                        ):
                            for k in range(0, cnt):
                                w_idx3: i64 = w_base + k
                                if w_idx3 < 0:
                                    w_idx3 = 0
                                if w_idx3 >= 16384:
                                    w_idx3 = 16383
                                w1: f32 = p1_w[w_idx3]
                                rx: i64 = rx0 + k
                                if rx < 0:
                                    rx = 0
                                if rx >= raw_w:
                                    rx = raw_w - 1
                                r_acc = r_acc + w1 * f32(src[ry, rx, 0])
                                g_acc = g_acc + w1 * f32(src[ry, rx, 1])
                                b_acc = b_acc + w1 * f32(src[ry, rx, 2])
                        out_base: i64 = out_i * 3
                        if out_base >= 0 and out_base + 2 < tmp_w3:
                            tmp[t, row_idx, out_base] = r_acc
                            tmp[t, row_idx, out_base + 1] = g_acc
                            tmp[t, row_idx, out_base + 2] = b_acc
            else:
                # Fallback for large tiles / downscale ratios where p1_out * p1_stride > 16384
                for row_idx in range(0, outer_span):
                    outer_k: i64 = outer_lo + row_idx
                    ry: i64 = outer_k
                    if flip_outer == 1:
                        ry = raw_h - 1 - outer_k
                    if ry < 0:
                        ry = 0
                    if ry >= raw_h:
                        ry = raw_h - 1
                    for out_i in range(0, p1_out):
                        c1f: f64 = f64(p1_box0) + (f64(out_i) + 0.5) * p1_scale - 0.5
                        c1f_32: f32 = f32(c1f)
                        l1f: i64 = i64(c1f - p1_support - 1.0)
                        if l1f < p1_box0:
                            l1f = p1_box0
                        if l1f >= p1_box1:
                            l1f = p1_box1 - 1
                        r1f: i64 = i64(c1f + p1_support + 1.0)
                        if r1f < l1f:
                            r1f = l1f
                        if r1f >= p1_box1:
                            r1f = p1_box1 - 1
                        w_sumf: f32 = f32(0.0)
                        r_accf: f32 = f32(0.0)
                        g_accf: f32 = f32(0.0)
                        b_accf: f32 = f32(0.0)
                        for k1 in range(l1f, r1f + 1):
                            dxf: f32 = (f32(k1) - c1f_32) * p1_inv_fs
                            if dxf < f32(0.0):
                                dxf = f32(0.0) - dxf
                            if dxf < f32(3.0):
                                lposf: f32 = dxf * f32(1024.0)
                                lif: i64 = i64(lposf)
                                if lif < 0:
                                    lif = 0
                                if lif > 3071:
                                    lif = 3071
                                lfracf: f32 = lposf - f32(lif)
                                lvf: f32 = lut[lif]
                                wtf: f32 = lvf + lfracf * (lut[lif + 1] - lvf)
                                rxf: i64 = k1
                                if flip_p1 == 1:
                                    rxf = raw_w - 1 - k1
                                if rxf < 0:
                                    rxf = 0
                                if rxf >= raw_w:
                                    rxf = raw_w - 1
                                w_sumf = w_sumf + wtf
                                r_accf = r_accf + wtf * f32(src[ry, rxf, 0])
                                g_accf = g_accf + wtf * f32(src[ry, rxf, 1])
                                b_accf = b_accf + wtf * f32(src[ry, rxf, 2])
                        out_basef: i64 = out_i * 3
                        if out_basef >= 0 and out_basef + 2 < tmp_w3:
                            if w_sumf > f32(1e-12):
                                inv_wf: f32 = f32(1.0) / w_sumf
                                tmp[t, row_idx, out_basef] = r_accf * inv_wf
                                tmp[t, row_idx, out_basef + 1] = g_accf * inv_wf
                                tmp[t, row_idx, out_basef + 2] = b_accf * inv_wf
                            else:
                                frxf: i64 = l1f
                                if flip_p1 == 1:
                                    frxf = raw_w - 1 - l1f
                                if frxf < 0:
                                    frxf = 0
                                if frxf >= raw_w:
                                    frxf = raw_w - 1
                                tmp[t, row_idx, out_basef] = f32(src[ry, frxf, 0])
                                tmp[t, row_idx, out_basef + 1] = f32(src[ry, frxf, 1])
                                tmp[t, row_idx, out_basef + 2] = f32(src[ry, frxf, 2])

            if exif_orientation <= 4:
                # Pass 2 (vertical): ty -> k -> tx, sequential row-by-row reads from tmp & writes to out
                for ty in range(0, tile_h):
                    cy: f64 = f64(by0) + (f64(ty) + 0.5) * scale_y - 0.5
                    cy32: f32 = f32(cy)
                    ly: i64 = i64(cy - support_y - 1.0)
                    if ly < outer_lo:
                        ly = outer_lo
                    if ly > outer_hi:
                        ly = outer_hi
                    ry_hi: i64 = i64(cy + support_y + 1.0)
                    if ry_hi < ly:
                        ry_hi = ly
                    if ry_hi > outer_hi:
                        ry_hi = outer_hi
                    ycnt: i64 = ry_hi - ly + 1
                    if ycnt > 4096:
                        cy_mid: i64 = i64(cy)
                        if cy_mid < outer_lo:
                            cy_mid = outer_lo
                        if cy_mid > outer_hi:
                            cy_mid = outer_hi
                        ly = cy_mid - 2048
                        if ly < outer_lo:
                            ly = outer_lo
                        if ly + 4095 > outer_hi:
                            ly = outer_hi - 4095
                        if ly < outer_lo:
                            ly = outer_lo
                        ycnt = 4096
                    row_off: i64 = ty * tile_w

                    w_sum2: f32 = f32(0.0)
                    for k in range(0, ycnt):
                        ky: i64 = ly + k
                        dy: f32 = (f32(ky) - cy32) * inv_fs_y
                        if dy < f32(0.0):
                            dy = f32(0.0) - dy
                        wy: f32 = f32(0.0)
                        if dy < f32(3.0):
                            lpos2: f32 = dy * f32(1024.0)
                            li2: i64 = i64(lpos2)
                            if li2 < 0:
                                li2 = 0
                            if li2 > 3071:
                                li2 = 3071
                            lfrac2: f32 = lpos2 - f32(li2)
                            lv2: f32 = lut[li2]
                            wy = lv2 + lfrac2 * (lut[li2 + 1] - lv2)
                        w_sum2 = w_sum2 + wy
                        p2_w_row[k] = wy

                    if w_sum2 > f32(1e-12):
                        inv_w2: f32 = f32(1.0) / w_sum2
                        for k in range(0, ycnt):
                            p2_w_row[k] = p2_w_row[k] * inv_w2
                    else:
                        p2_w_row[0] = f32(1.0)
                        ycnt = 1

                    for tx in range(0, tile_w):
                        pix_idx0: i64 = row_off + tx
                        if pix_idx0 >= 0 and pix_idx0 < plane_sz:
                            out[t, 0, pix_idx0] = f32(0.0)
                            out[t, 1, pix_idx0] = f32(0.0)
                            out[t, 2, pix_idx0] = f32(0.0)

                    for k in range(0, ycnt):
                        wy2: f32 = p2_w_row[k]
                        if wy2 != f32(0.0):
                            r_idx: i64 = (ly - outer_lo) + k
                            if r_idx >= 0 and r_idx < tmp_h:
                                for tx in range(0, tile_w):
                                    tx_base: i64 = tx * 3
                                    pix_idx: i64 = row_off + tx
                                    if tx_base >= 0 and tx_base + 2 < tmp_w3 and pix_idx >= 0 and pix_idx < plane_sz:
                                        out[t, 0, pix_idx] = out[t, 0, pix_idx] + wy2 * tmp[t, r_idx, tx_base]
                                        out[t, 1, pix_idx] = out[t, 1, pix_idx] + wy2 * tmp[t, r_idx, tx_base + 1]
                                        out[t, 2, pix_idx] = out[t, 2, pix_idx] + wy2 * tmp[t, r_idx, tx_base + 2]

                    for tx in range(0, tile_w):
                        pix_idx2: i64 = row_off + tx
                        if pix_idx2 >= 0 and pix_idx2 < plane_sz:
                            rf: f32 = out[t, 0, pix_idx2]
                            gf: f32 = out[t, 1, pix_idx2]
                            bf: f32 = out[t, 2, pix_idx2]
                            if rf < f32(0.0):
                                rf = f32(0.0)
                            if rf > f32(255.0):
                                rf = f32(255.0)
                            if gf < f32(0.0):
                                gf = f32(0.0)
                            if gf > f32(255.0):
                                gf = f32(255.0)
                            if bf < f32(0.0):
                                bf = f32(0.0)
                            if bf > f32(255.0):
                                bf = f32(255.0)
                            out[t, 0, pix_idx2] = rf * inv_s0 + b0
                            out[t, 1, pix_idx2] = gf * inv_s1 + b1
                            out[t, 2, pix_idx2] = bf * inv_s2 + b2
            else:
                # Pass 2 (oriented horizontal): tx -> k -> ty, sequential row-by-row reads from tmp
                for tx in range(0, tile_w):
                    cx: f64 = f64(bx0) + (f64(tx) + 0.5) * scale_x - 0.5
                    cx32: f32 = f32(cx)
                    lx: i64 = i64(cx - support_x - 1.0)
                    if lx < outer_lo:
                        lx = outer_lo
                    if lx > outer_hi:
                        lx = outer_hi
                    rx_hi: i64 = i64(cx + support_x + 1.0)
                    if rx_hi < lx:
                        rx_hi = lx
                    if rx_hi > outer_hi:
                        rx_hi = outer_hi
                    xcnt: i64 = rx_hi - lx + 1
                    if xcnt > 4096:
                        cx_mid: i64 = i64(cx)
                        if cx_mid < outer_lo:
                            cx_mid = outer_lo
                        if cx_mid > outer_hi:
                            cx_mid = outer_hi
                        lx = cx_mid - 2048
                        if lx < outer_lo:
                            lx = outer_lo
                        if lx + 4095 > outer_hi:
                            lx = outer_hi - 4095
                        if lx < outer_lo:
                            lx = outer_lo
                        xcnt = 4096

                    w_sum2: f32 = f32(0.0)
                    for k in range(0, xcnt):
                        kx: i64 = lx + k
                        dx: f32 = (f32(kx) - cx32) * inv_fs_x
                        if dx < f32(0.0):
                            dx = f32(0.0) - dx
                        wx: f32 = f32(0.0)
                        if dx < f32(3.0):
                            lpos2: f32 = dx * f32(1024.0)
                            li2: i64 = i64(lpos2)
                            if li2 < 0:
                                li2 = 0
                            if li2 > 3071:
                                li2 = 3071
                            lfrac2: f32 = lpos2 - f32(li2)
                            lv2: f32 = lut[li2]
                            wx = lv2 + lfrac2 * (lut[li2 + 1] - lv2)
                        w_sum2 = w_sum2 + wx
                        p2_w_row[k] = wx

                    if w_sum2 > f32(1e-12):
                        inv_w2: f32 = f32(1.0) / w_sum2
                        for k in range(0, xcnt):
                            p2_w_row[k] = p2_w_row[k] * inv_w2
                    else:
                        p2_w_row[0] = f32(1.0)
                        xcnt = 1

                    for ty in range(0, tile_h):
                        pix_idx0: i64 = ty * tile_w + tx
                        if pix_idx0 >= 0 and pix_idx0 < plane_sz:
                            out[t, 0, pix_idx0] = f32(0.0)
                            out[t, 1, pix_idx0] = f32(0.0)
                            out[t, 2, pix_idx0] = f32(0.0)

                    for k in range(0, xcnt):
                        wx2: f32 = p2_w_row[k]
                        if wx2 != f32(0.0):
                            c_idx: i64 = (lx - outer_lo) + k
                            if c_idx >= 0 and c_idx < tmp_h:
                                for ty in range(0, tile_h):
                                    ty_base: i64 = ty * 3
                                    pix_idx: i64 = ty * tile_w + tx
                                    if ty_base >= 0 and ty_base + 2 < tmp_w3 and pix_idx >= 0 and pix_idx < plane_sz:
                                        out[t, 0, pix_idx] = out[t, 0, pix_idx] + wx2 * tmp[t, c_idx, ty_base]
                                        out[t, 1, pix_idx] = out[t, 1, pix_idx] + wx2 * tmp[t, c_idx, ty_base + 1]
                                        out[t, 2, pix_idx] = out[t, 2, pix_idx] + wx2 * tmp[t, c_idx, ty_base + 2]

                    for ty in range(0, tile_h):
                        pix_idx2: i64 = ty * tile_w + tx
                        if pix_idx2 >= 0 and pix_idx2 < plane_sz:
                            rf: f32 = out[t, 0, pix_idx2]
                            gf: f32 = out[t, 1, pix_idx2]
                            bf: f32 = out[t, 2, pix_idx2]
                            if rf < f32(0.0):
                                rf = f32(0.0)
                            if rf > f32(255.0):
                                rf = f32(255.0)
                            if gf < f32(0.0):
                                gf = f32(0.0)
                            if gf > f32(255.0):
                                gf = f32(255.0)
                            if bf < f32(0.0):
                                bf = f32(0.0)
                            if bf > f32(255.0):
                                bf = f32(255.0)
                            out[t, 0, pix_idx2] = rf * inv_s0 + b0
                            out[t, 1, pix_idx2] = gf * inv_s1 + b1
                            out[t, 2, pix_idx2] = bf * inv_s2 + b2
        return n_tiles

    return stdlib_exif_lanczos_multicrop_norm_f32


@lru_cache(maxsize=1)
def get_exif_lanczos_pass1_rows_f32() -> Any:
    """Load-balanced row-parallel Pass-1 Lanczos-3 kernel across all crops (`for r in prange(0, total_rows)`).

    Flattens all tiles' source rows into a single contiguous `tmp[total_rows, p1_out * 3]`
    array so large tiles (e.g., full-image tile 0 in 1+4 multicrop) are shared evenly across
    every worker thread instead of bottlenecking on a single core.
    """

    @verified
    def stdlib_exif_lanczos_pass1_rows_f32(
        src: Slice3D[u8],
        row_tile: Slice[i32],
        row_ry: Slice[i32],
        p1_start: Slice2D[i32],
        p1_cnt: Slice2D[i32],
        p1_w: Slice3D[f32],
        tmp: MutSlice2D[f32],
    ) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 3)
        requires(dim0(src) <= 16384)
        requires(dim1(src) <= 16384)
        requires(len(row_tile) >= 1)
        requires(len(row_tile) <= 1000000)
        requires(len(row_ry) == len(row_tile))
        requires(rows(p1_start) >= 1)
        requires(rows(p1_start) <= 4096)
        requires(cols(p1_start) >= 1)
        requires(cols(p1_start) <= 4096)
        requires(rows(p1_cnt) == rows(p1_start))
        requires(cols(p1_cnt) == cols(p1_start))
        requires(dim0(p1_w) == rows(p1_start))
        requires(dim1(p1_w) == cols(p1_start))
        requires(dim2(p1_w) >= 1)
        requires(dim2(p1_w) <= 4096)
        requires(rows(tmp) == len(row_tile))
        requires(cols(tmp) == cols(p1_start) * 3)
        requires(finite(p1_w))
        ensures(result >= 1)
        raw_h: i64 = dim0(src)
        raw_w: i64 = dim1(src)
        n_tiles: i64 = rows(p1_start)
        p1_out: i64 = cols(p1_start)
        max_taps: i64 = dim2(p1_w)
        total_rows: i64 = len(row_tile)
        tmp_w3: i64 = cols(tmp)
        for r in prange(0, total_rows):
            t: i64 = i64(row_tile[r])
            if t < 0:
                t = 0
            if t >= n_tiles:
                t = n_tiles - 1
            ry: i64 = i64(row_ry[r])
            if ry < 0:
                ry = 0
            if ry >= raw_h:
                ry = raw_h - 1
            for out_i in range(0, p1_out):
                rx0: i64 = i64(p1_start[t, out_i])
                cnt: i64 = i64(p1_cnt[t, out_i])
                r_acc: f32 = f32(0.0)
                g_acc: f32 = f32(0.0)
                b_acc: f32 = f32(0.0)
                if rx0 >= 0 and rx0 < raw_w and cnt >= 1 and cnt <= max_taps:
                    if rx0 + cnt <= raw_w:
                        for k in range(0, cnt):
                            w1: f32 = p1_w[t, out_i, k]
                            rx: i64 = rx0 + k
                            if rx >= 0 and rx < raw_w:
                                r_acc = r_acc + w1 * f32(src[ry, rx, 0])
                                g_acc = g_acc + w1 * f32(src[ry, rx, 1])
                                b_acc = b_acc + w1 * f32(src[ry, rx, 2])
                out_base: i64 = out_i * 3
                if out_base >= 0 and out_base + 2 < tmp_w3:
                    tmp[r, out_base] = r_acc
                    tmp[r, out_base + 1] = g_acc
                    tmp[r, out_base + 2] = b_acc
        return total_rows

    return stdlib_exif_lanczos_pass1_rows_f32


@lru_cache(maxsize=1)
def get_exif_lanczos_pass2_rows_f32() -> Any:
    """Load-balanced row-parallel Pass-2 Lanczos-3 + CHW norm kernel (`for job in prange(0, n_tiles * 3 * tile_h)`).

    Writes directly into a zero-copy 2D view `out_2d[n_tiles * 3 * tile_h, tile_w]` of the
    `(n_tiles, 3, tile_h, tile_w)` output tensor, handling both standard (`transposed=0`, EXIF 1..4)
    and transposed (`transposed=1`, EXIF 5..8) orientations with zero tile load imbalance.
    """

    @verified
    def stdlib_exif_lanczos_pass2_rows_f32(
        tmp: Slice2D[f32],
        tile_row_off: Slice[i32],
        p2_start: Slice2D[i32],
        p2_cnt: Slice2D[i32],
        p2_w: Slice3D[f32],
        inv_s: Slice[f32],
        bias: Slice[f32],
        tile_h: i64,
        transposed: i64,
        out_2d: MutSlice2D[f32],
    ) -> i64:
        requires(rows(tmp) >= 1)
        requires(rows(tmp) <= 1000000)
        requires(cols(tmp) >= 3)
        requires(cols(tmp) <= 12288)
        requires(len(tile_row_off) >= 1)
        requires(len(tile_row_off) <= 4096)
        requires(rows(p2_start) == len(tile_row_off))
        requires(cols(p2_start) >= 1)
        requires(cols(p2_start) <= 4096)
        requires(rows(p2_cnt) == len(tile_row_off))
        requires(cols(p2_cnt) == cols(p2_start))
        requires(dim0(p2_w) == len(tile_row_off))
        requires(dim1(p2_w) == cols(p2_start))
        requires(dim2(p2_w) >= 1)
        requires(dim2(p2_w) <= 4096)
        requires(len(inv_s) == 3)
        requires(len(bias) == 3)
        requires(tile_h >= 1)
        requires(tile_h <= 4096)
        requires(transposed >= 0)
        requires(transposed <= 1)
        requires(rows(out_2d) >= 3)
        requires(rows(out_2d) <= 50331648)
        requires(cols(out_2d) >= 1)
        requires(cols(out_2d) <= 4096)
        requires(finite(tmp))
        requires(finite(p2_w))
        requires(finite(inv_s))
        requires(finite(bias))
        ensures(result >= 1)
        total_rows: i64 = rows(tmp)
        tmp_w3: i64 = cols(tmp)
        n_tiles: i64 = len(tile_row_off)
        p2_out: i64 = cols(p2_start)
        max_taps: i64 = dim2(p2_w)
        tile_w: i64 = cols(out_2d)
        n_jobs: i64 = rows(out_2d)
        tile_stride: i64 = 3 * tile_h
        zero_f: f32 = f32(0.0)
        max_f: f32 = f32(255.0)
        for job in prange(0, n_jobs):
            t: i64 = job // tile_stride
            if t < 0:
                t = 0
            if t >= n_tiles:
                t = n_tiles - 1
            rem: i64 = job - t * tile_stride
            if rem < 0:
                rem = 0
            if rem >= tile_stride:
                rem = tile_stride - 1
            c: i64 = rem // tile_h
            if c < 0:
                c = 0
            if c > 2:
                c = 2
            ty: i64 = rem - c * tile_h
            if ty < 0:
                ty = 0
            if ty >= tile_h:
                ty = tile_h - 1
            sc: f32 = inv_s[c]
            bc: f32 = bias[c]
            base_row: i64 = i64(tile_row_off[t])
            if transposed == 0:
                if ty < p2_out:
                    r0: i64 = base_row + i64(p2_start[t, ty])
                    cnt: i64 = i64(p2_cnt[t, ty])
                    for tx in range(0, tile_w):
                        out_2d[job, tx] = zero_f
                    if r0 >= 0 and r0 < total_rows and cnt >= 1 and cnt <= max_taps:
                        if r0 + cnt <= total_rows:
                            for k in range(0, cnt):
                                wy: f32 = p2_w[t, ty, k]
                                rr: i64 = r0 + k
                                if rr >= 0 and rr < total_rows:
                                    for tx in range(0, tile_w):
                                        col_idx: i64 = tx * 3 + c
                                        if col_idx >= 0 and col_idx < tmp_w3:
                                            out_2d[job, tx] = out_2d[job, tx] + wy * tmp[rr, col_idx]
                    for tx in range(0, tile_w):
                        v: f32 = out_2d[job, tx]
                        if v < zero_f:
                            v = zero_f
                        if v > max_f:
                            v = max_f
                        out_2d[job, tx] = v * sc + bc
            else:
                ty_col: i64 = ty * 3 + c
                if ty_col >= 0 and ty_col < tmp_w3:
                    for tx in range(0, tile_w):
                        acc: f32 = zero_f
                        if tx < p2_out:
                            r0_t: i64 = base_row + i64(p2_start[t, tx])
                            cnt_t: i64 = i64(p2_cnt[t, tx])
                            if r0_t >= 0 and r0_t < total_rows and cnt_t >= 1 and cnt_t <= max_taps:
                                if r0_t + cnt_t <= total_rows:
                                    for k in range(0, cnt_t):
                                        rt: i64 = r0_t + k
                                        if rt >= 0 and rt < total_rows:
                                            acc = acc + p2_w[t, tx, k] * tmp[rt, ty_col]
                        if acc < zero_f:
                            acc = zero_f
                        if acc > max_f:
                            acc = max_f
                        out_2d[job, tx] = acc * sc + bc
        return n_jobs

    return stdlib_exif_lanczos_pass2_rows_f32


def _build_lanczos3_weights_1d(
    box0: Any,
    box1: Any,
    out_len: int,
    *,
    flip: bool = False,
    flip_limit: int = 0,
    relative_to_box0: bool = False,
) -> PyTuple[Any, Any, Any]:
    """Vectorized 1D Lanczos-3 filter table builder across `n_tiles` crops (`< 60 us` for 5 tiles)."""
    n_tiles = int(box0.shape[0])
    b0 = box0.astype(np.int64)
    b1 = box1.astype(np.int64)
    spans = np.maximum(1, b1 - b0)
    scales = spans.astype(np.float64) / float(out_len)
    fscales = np.maximum(1.0, scales)
    supports = 3.0 * fscales
    max_taps = max(1, int(np.max(np.minimum(spans, np.ceil(2.0 * supports).astype(np.int64) + 3))))
    if max_taps > 4096:
        max_taps = 4096

    starts = np.empty((n_tiles, out_len), dtype=np.int32)
    cnts = np.empty((n_tiles, out_len), dtype=np.int32)
    weights = np.zeros((n_tiles, out_len, max_taps), dtype=np.float32)

    out_idx = np.arange(out_len, dtype=np.float64) + 0.5
    tap_offs = np.arange(max_taps, dtype=np.int64)[None, :]
    for t in range(n_tiles):
        lo_b = int(b0[t])
        hi_b = int(b1[t])
        sc = float(scales[t])
        fsc = float(fscales[t])
        sup = float(supports[t])
        centers = float(lo_b) + out_idx * sc - 0.5
        l_arr = np.clip(np.floor(centers - sup).astype(np.int64), lo_b, hi_b - 1)
        r_arr = np.clip(np.ceil(centers + sup).astype(np.int64), l_arr, hi_b - 1)
        c_arr = np.minimum(r_arr - l_arr + 1, max_taps)
        r_arr = l_arr + c_arr - 1

        ks = l_arr[:, None] + tap_offs
        valid = tap_offs < c_arr[:, None]
        dx = (ks.astype(np.float64) - centers[:, None]) / fsc
        adx = np.abs(dx)
        in_sup = valid & (adx < 3.0)
        dx_s = np.where(in_sup, dx, 0.0)
        wt = np.where(in_sup, np.sinc(dx_s) * np.sinc(dx_s / 3.0), 0.0)
        wsum = wt.sum(axis=1)
        good = wsum > 1e-12
        safe_sum = np.where(good, wsum, 1.0)
        wt = np.where(good[:, None], wt / safe_sum[:, None], 0.0)
        if not bool(np.all(good)):
            wt[~good, 0] = 1.0
            c_arr = np.where(good, c_arr, 1)
            r_arr = l_arr + c_arr - 1

        if flip:
            # Reverse active weights per row so Pass-1 reads stay forward-contiguous on src
            rev_w = np.zeros_like(wt, dtype=np.float32)
            for oi in range(out_len):
                ci = int(c_arr[oi])
                rev_w[oi, :ci] = wt[oi, ci - 1 :: -1].astype(np.float32)
            weights[t] = rev_w
            starts[t] = (flip_limit - 1 - r_arr).astype(np.int32)
        else:
            weights[t] = wt.astype(np.float32)
            starts[t] = ((l_arr - lo_b) if relative_to_box0 else l_arr).astype(np.int32)
        cnts[t] = c_arr.astype(np.int32)
    return starts, cnts, weights


def exif_lanczos_multicrop_norm_f32(
    image_hwc: Any,
    crop_boxes: Any,
    tile_h: int,
    tile_w: int,
    exif_orientation: int = 1,
    mean: PyTuple[float, float, float] = (0.485, 0.456, 0.406),
    std: PyTuple[float, float, float] = (0.229, 0.224, 0.225),
    out: Optional[Any] = None,
) -> Any:
    """Two-pass separable `prange` multi-tile cropper fusing 8-way EXIF + Lanczos-3 + CHW norm.

    Zero full-frame rotation copies and contiguous stride-3 source reads for all 8 EXIF tags.
    `crop_boxes` has shape `(n_tiles, 4)` with `(y0, x0, y1, x1)` in **oriented** frame coords.
    Returns `float32` array of shape `(n_tiles, 3, tile_h, tile_w)`.
    """
    if np is None:
        raise ImportError("exif_lanczos_multicrop_norm_f32 requires numpy")
    th = int(tile_h)
    tw = int(tile_w)
    ori = int(exif_orientation)
    if th < 1 or tw < 1 or th > 4096 or tw > 4096:
        raise ValueError(f"tile_h={th}, tile_w={tw} must be in [1, 4096]")
    if ori < 1 or ori > 8:
        raise ValueError(f"exif_orientation must be in [1, 8], got {ori}")
    src = np.ascontiguousarray(image_hwc, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 3:
        raise ValueError(
            f"exif_lanczos_multicrop_norm_f32 expects shape (H, W, 3), got {src.shape}"
        )
    if src.shape[0] < 1 or src.shape[1] < 1 or src.shape[0] > 16384 or src.shape[1] > 16384:
        raise ValueError(f"source spatial dimensions must be in [1, 16384], got {src.shape[:2]}")
    boxes = np.ascontiguousarray(crop_boxes, dtype=np.int32)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"crop_boxes must have shape (n_tiles, 4), got {boxes.shape}")
    n_tiles = int(boxes.shape[0])
    if n_tiles < 1 or n_tiles > 4096:
        raise ValueError(f"n_tiles must be in [1, 4096], got {n_tiles}")
    m0, m1, m2 = float(mean[0]), float(mean[1]), float(mean[2])
    s0, s1, s2 = float(std[0]), float(std[1]), float(std[2])
    if any(not math.isfinite(v) or v == 0.0 for v in (s0, s1, s2)):
        raise ValueError(f"std entries must be finite and non-zero, got {std!r}")
    if any(not math.isfinite(v) for v in (m0, m1, m2)):
        raise ValueError(f"mean entries must be finite, got {mean!r}")
    inv_s0 = float(np.float32(1.0 / (255.0 * s0)))
    inv_s1 = float(np.float32(1.0 / (255.0 * s1)))
    inv_s2 = float(np.float32(1.0 / (255.0 * s2)))
    b0 = float(np.float32(-m0 / s0))
    b1 = float(np.float32(-m1 / s1))
    b2 = float(np.float32(-m2 / s2))
    raw_h = int(src.shape[0])
    raw_w = int(src.shape[1])
    if ori >= 5:
        ori_h, ori_w = raw_w, raw_h
    else:
        ori_h, ori_w = raw_h, raw_w
    by0 = np.clip(boxes[:, 0].astype(np.int64), 0, ori_h - 1)
    by1 = np.clip(boxes[:, 2].astype(np.int64), by0 + 1, ori_h)
    bx0 = np.clip(boxes[:, 1].astype(np.int64), 0, ori_w - 1)
    bx1 = np.clip(boxes[:, 3].astype(np.int64), bx0 + 1, ori_w)

    flip_x = ori in (2, 3, 6, 7)
    flip_y = ori in (3, 4, 7, 8)
    if ori <= 4:
        p1_b0, p1_b1, p1_out, flip_p1 = bx0, bx1, tw, flip_x
        o_b0, o_b1, p2_out, flip_o = by0, by1, th, flip_y
        transposed = 0
    else:
        p1_b0, p1_b1, p1_out, flip_p1 = by0, by1, th, flip_y
        o_b0, o_b1, p2_out, flip_o = bx0, bx1, tw, flip_x
        transposed = 1

    o_spans = np.maximum(1, o_b1 - o_b0)
    total_rows = int(np.sum(o_spans))
    out_shape_4d = (n_tiles, 3, th, tw)
    if out is None:
        out_4d = np.empty(out_shape_4d, dtype=np.float32)
    else:
        out_4d = _validate_vision_out_f32(out, out_shape_4d, "exif_lanczos_multicrop_norm_f32")

    if total_rows <= 1000000:
        row_tile = np.empty(total_rows, dtype=np.int32)
        row_ry = np.empty(total_rows, dtype=np.int32)
        tile_row_off = np.empty(n_tiles, dtype=np.int32)
        cur = 0
        for t in range(n_tiles):
            lo_o = int(o_b0[t])
            hi_o = int(o_b1[t])
            sp = hi_o - lo_o
            tile_row_off[t] = cur
            row_tile[cur : cur + sp] = t
            ks = np.arange(lo_o, hi_o, dtype=np.int32)
            row_ry[cur : cur + sp] = (raw_h - 1 - ks) if flip_o else ks
            cur += sp

        p1_start, p1_cnt, p1_w = _build_lanczos3_weights_1d(
            p1_b0, p1_b1, p1_out, flip=flip_p1, flip_limit=raw_w, relative_to_box0=False
        )
        p2_start, p2_cnt, p2_w = _build_lanczos3_weights_1d(
            o_b0, o_b1, p2_out, flip=False, relative_to_box0=True
        )
        tmp = np.empty((total_rows, p1_out * 3), dtype=np.float32)
        get_exif_lanczos_pass1_rows_f32()(src, row_tile, row_ry, p1_start, p1_cnt, p1_w, tmp)
        inv_s_arr = np.array([inv_s0, inv_s1, inv_s2], dtype=np.float32)
        bias_arr = np.array([b0, b1, b2], dtype=np.float32)
        out_2d = out_4d.reshape(n_tiles * 3 * th, tw)
        get_exif_lanczos_pass2_rows_f32()(
            tmp, tile_row_off, p2_start, p2_cnt, p2_w, inv_s_arr, bias_arr, th, transposed, out_2d
        )
        return out_4d

    # Fallback for gigantic (> 1M total packed rows) multi-crop batches
    max_span = max(1, int(np.max(o_spans)))
    tmp_3d = np.empty((n_tiles, max_span, p1_out * 3), dtype=np.float32)
    out_3d = out_4d.reshape((n_tiles, 3, th * tw))
    get_exif_lanczos_multicrop_norm_f32()(
        src, boxes, tmp_3d, out_3d, th, tw, ori, inv_s0, inv_s1, inv_s2, b0, b1, b2
    )
    return out_4d


@lru_cache(maxsize=1)
def get_video_letterbox_grid_u8() -> Any:
    """Verified `prange` fused multi-frame aspect-preserving letterbox + grid tiling (`u8` RGB).

    Tiles `frames[0..N-1]` (`[N, H, W, 3]`) into a `[grid_rows * tile_h, grid_cols * tile_w, 3]`
    canvas with uniform background fill `(bg_r, bg_g, bg_b)`.
    Zero PIL `Image.resize` / `paste` intermediate allocations.
    """

    @verified
    def stdlib_video_letterbox_grid_u8(
        frames: Slice3D[u8],
        n_frames: i64,
        src_h: i64,
        src_w: i64,
        tile_h: i64,
        tile_w: i64,
        grid_rows: i64,
        grid_cols: i64,
        bg_r: u8,
        bg_g: u8,
        bg_b: u8,
        out_rgb: MutSlice3D[u8],
    ) -> i64:
        requires(dim0(frames) >= 1)
        requires(dim0(frames) <= 1048576)
        requires(dim1(frames) >= 1)
        requires(dim1(frames) <= 16384)
        requires(dim2(frames) == 3)
        requires(n_frames >= 1)
        requires(n_frames <= 1024)
        requires(src_h >= 1)
        requires(src_h <= 16384)
        requires(src_w >= 1)
        requires(src_w <= 16384)
        requires(dim0(frames) == n_frames * src_h)
        requires(dim1(frames) == src_w)
        requires(tile_h >= 1)
        requires(tile_h <= 4096)
        requires(tile_w >= 1)
        requires(tile_w <= 4096)
        requires(grid_rows >= 1)
        requires(grid_rows <= 64)
        requires(grid_cols >= 1)
        requires(grid_cols <= 64)
        requires(dim0(out_rgb) == grid_rows * tile_h)
        requires(dim1(out_rgb) == grid_cols * tile_w)
        requires(dim2(out_rgb) == 3)
        ensures(result >= 1)
        out_h: i64 = dim0(out_rgb)
        out_w: i64 = dim1(out_rgb)
        fit_h: i64 = tile_h
        fit_w: i64 = tile_w
        if src_w * tile_h >= src_h * tile_w:
            fit_w = tile_w
            fit_h = (src_h * tile_w) // src_w
        else:
            fit_h = tile_h
            fit_w = (src_w * tile_h) // src_h
        if fit_h < 1:
            fit_h = 1
        if fit_w < 1:
            fit_w = 1
        if fit_h > tile_h:
            fit_h = tile_h
        if fit_w > tile_w:
            fit_w = tile_w
        off_y: i64 = (tile_h - fit_h) // 2
        off_x: i64 = (tile_w - fit_w) // 2
        inv_fh: f32 = f32(src_h) / f32(fit_h)
        inv_fw: f32 = f32(src_w) / f32(fit_w)
        half_f: f32 = f32(0.5)
        max_sy: f32 = f32(src_h - 1)
        max_sx: f32 = f32(src_w - 1)
        frames_dim0: i64 = dim0(frames)

        for gy in prange(0, out_h):
            gr: i64 = gy // tile_h
            ly: i64 = gy - gr * tile_h
            in_y: i64 = 0
            sy0: i64 = 0
            sy1: i64 = 0
            wy: f32 = f32(0.0)
            wy1: f32 = f32(1.0)
            if ly >= off_y and ly < off_y + fit_h:
                in_y = 1
                syf: f32 = (f32(ly - off_y) + half_f) * inv_fh - half_f
                if syf < f32(0.0):
                    syf = f32(0.0)
                if syf > max_sy:
                    syf = max_sy
                sy0 = i64(syf)
                if sy0 < 0:
                    sy0 = 0
                if sy0 >= src_h:
                    sy0 = src_h - 1
                sy1 = sy0 + 1
                if sy1 >= src_h:
                    sy1 = src_h - 1
                wy = syf - f32(sy0)
                wy1 = f32(1.0) - wy
            for gx in range(0, out_w):
                gc: i64 = gx // tile_w
                lx: i64 = gx - gc * tile_w
                f_idx: i64 = gr * grid_cols + gc
                if in_y == 1 and f_idx >= 0 and f_idx < n_frames and lx >= off_x and lx < off_x + fit_w:
                    sxf: f32 = (f32(lx - off_x) + half_f) * inv_fw - half_f
                    if sxf < f32(0.0):
                        sxf = f32(0.0)
                    if sxf > max_sx:
                        sxf = max_sx
                    sx0: i64 = i64(sxf)
                    if sx0 < 0:
                        sx0 = 0
                    if sx0 >= src_w:
                        sx0 = src_w - 1
                    sx1: i64 = sx0 + 1
                    if sx1 >= src_w:
                        sx1 = src_w - 1
                    wx: f32 = sxf - f32(sx0)
                    wx1: f32 = f32(1.0) - wx
                    r0: i64 = f_idx * src_h + sy0
                    r1: i64 = f_idx * src_h + sy1
                    if r0 >= 0 and r0 < frames_dim0 and r1 >= 0 and r1 < frames_dim0:
                        w00: f32 = wy1 * wx1
                        w01: f32 = wy1 * wx
                        w10: f32 = wy * wx1
                        w11: f32 = wy * wx
                        rv: i64 = i64(
                            w00 * f32(frames[r0, sx0, 0])
                            + w01 * f32(frames[r0, sx1, 0])
                            + w10 * f32(frames[r1, sx0, 0])
                            + w11 * f32(frames[r1, sx1, 0])
                            + half_f
                        )
                        gv: i64 = i64(
                            w00 * f32(frames[r0, sx0, 1])
                            + w01 * f32(frames[r0, sx1, 1])
                            + w10 * f32(frames[r1, sx0, 1])
                            + w11 * f32(frames[r1, sx1, 1])
                            + half_f
                        )
                        bv: i64 = i64(
                            w00 * f32(frames[r0, sx0, 2])
                            + w01 * f32(frames[r0, sx1, 2])
                            + w10 * f32(frames[r1, sx0, 2])
                            + w11 * f32(frames[r1, sx1, 2])
                            + half_f
                        )
                        if rv < 0:
                            rv = 0
                        if rv > 255:
                            rv = 255
                        if gv < 0:
                            gv = 0
                        if gv > 255:
                            gv = 255
                        if bv < 0:
                            bv = 0
                        if bv > 255:
                            bv = 255
                        out_rgb[gy, gx, 0] = u8(rv)
                        out_rgb[gy, gx, 1] = u8(gv)
                        out_rgb[gy, gx, 2] = u8(bv)
                    else:
                        out_rgb[gy, gx, 0] = bg_r
                        out_rgb[gy, gx, 1] = bg_g
                        out_rgb[gy, gx, 2] = bg_b
                else:
                    out_rgb[gy, gx, 0] = bg_r
                    out_rgb[gy, gx, 1] = bg_g
                    out_rgb[gy, gx, 2] = bg_b
        return n_frames

    return stdlib_video_letterbox_grid_u8


def video_letterbox_grid_u8(
    frames_nhwc: Any,
    tile_h: int,
    tile_w: int,
    grid_rows: int,
    grid_cols: int,
    bg_rgb: PyTuple[int, int, int] = (255, 255, 255),
    out: Optional[Any] = None,
) -> Any:
    """Fuse multi-frame aspect-preserving letterbox resize + RGB grid tiling into one `u8` buffer."""
    if np is None:
        raise ImportError("video_letterbox_grid_u8 requires numpy")
    fa = np.ascontiguousarray(frames_nhwc, dtype=np.uint8)
    if fa.ndim != 4 or fa.shape[3] != 3:
        raise ValueError(f"Expected (N, H, W, 3) uint8 frames, got shape {fa.shape}")
    n_f, sh, sw, _ = [int(x) for x in fa.shape]
    th, tw, gr, gc = int(tile_h), int(tile_w), int(grid_rows), int(grid_cols)
    if th < 1 or th > 4096 or tw < 1 or tw > 4096:
        raise ValueError(f"tile_h and tile_w must be in [1, 4096], got ({th}, {tw})")
    if gr < 1 or gr > 64 or gc < 1 or gc > 64:
        raise ValueError(f"grid_rows and grid_cols must be in [1, 64], got ({gr}, {gc})")
    if len(bg_rgb) != 3:
        raise ValueError(f"bg_rgb must have 3 elements, got {bg_rgb!r}")
    br, bg, bb = int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2])
    if not (0 <= br <= 255 and 0 <= bg <= 255 and 0 <= bb <= 255):
        raise ValueError(f"bg_rgb channels must be in [0, 255], got {(br, bg, bb)}")
    out_shape = (gr * th, gc * tw, 3)
    if out is None:
        oa = np.empty(out_shape, dtype=np.uint8)
    else:
        if not (
            isinstance(out, np.ndarray)
            and out.dtype == np.uint8
            and out.shape == out_shape
            and out.flags.c_contiguous
            and out.flags.writeable
        ):
            raise ValueError(
                f"video_letterbox_grid_u8: out must be a writable C-contiguous uint8 numpy.ndarray of shape {out_shape}"
            )
        oa = out
    if n_f == 0 or sh == 0 or sw == 0:
        oa[:, :, 0] = br
        oa[:, :, 1] = bg
        oa[:, :, 2] = bb
        return oa
    if n_f > 1024 or sh > 16384 or sw > 16384 or n_f * sh > 1048576:
        raise ValueError(
            f"video_letterbox_grid_u8: frames shape {fa.shape} exceeds kernel bounds (N<=1024, H,W<=16384, N*H<=1048576)"
        )
    get_video_letterbox_grid_u8()(
        fa.reshape((n_f * sh, sw, 3)),
        n_f,
        sh,
        sw,
        th,
        tw,
        gr,
        gc,
        br,
        bg,
        bb,
        oa,
    )
    return oa


@lru_cache(maxsize=1)
def get_yolo_letterbox_bgr2rgb_chw_norm_f32() -> Any:
    """Verified single-pass `prange` fused YOLO LetterBox + BGR->RGB + HWC->CHW + scale/bias normalizer."""

    @verified
    def stdlib_yolo_letterbox_bgr2rgb_chw_norm_f32(
        src: Slice3D[u8],
        out: MutSlice3D[f32],
        sx0_lut: MutSlice[i32],
        sx1_lut: MutSlice[i32],
        wx_lut: MutSlice[f32],
        new_unpad_h: i64,
        new_unpad_w: i64,
        top: i64,
        left: i64,
        pad_r: f32,
        pad_g: f32,
        pad_b: f32,
        bgr_to_rgb: i64,
        scale_r: f32,
        scale_g: f32,
        scale_b: f32,
        bias_r: f32,
        bias_g: f32,
        bias_b: f32,
    ) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 3)
        requires(dim0(src) <= 16384)
        requires(dim1(src) <= 16384)
        requires(dim0(out) == 3)
        requires(dim1(out) >= 1)
        requires(dim2(out) >= 1)
        requires(dim1(out) <= 16384)
        requires(dim2(out) <= 16384)
        requires(new_unpad_h >= 1)
        requires(new_unpad_w >= 1)
        requires(new_unpad_h <= 16384)
        requires(new_unpad_w <= 16384)
        requires(len(sx0_lut) == new_unpad_w)
        requires(len(sx1_lut) == new_unpad_w)
        requires(len(wx_lut) == new_unpad_w)
        requires(top >= 0)
        requires(left >= 0)
        requires(top + new_unpad_h <= dim1(out))
        requires(left + new_unpad_w <= dim2(out))
        requires(finite(pad_r))
        requires(finite(pad_g))
        requires(finite(pad_b))
        requires(finite(scale_r))
        requires(finite(scale_g))
        requires(finite(scale_b))
        requires(finite(bias_r))
        requires(finite(bias_g))
        requires(finite(bias_b))
        ensures(result >= 1)

        in_h: i64 = dim0(src)
        in_w: i64 = dim1(src)
        out_h: i64 = dim1(out)
        out_w: i64 = dim2(out)
        y_end: i64 = top + new_unpad_h
        x_end: i64 = left + new_unpad_w
        same_size: i64 = 0
        if new_unpad_h == in_h and new_unpad_w == in_w:
            same_size = 1

        half_f: f32 = f32(0.5)
        zero_f: f32 = f32(0.0)
        one_f: f32 = f32(1.0)
        sy_scale: f32 = f32(in_h) / f32(new_unpad_h)
        sx_scale: f32 = f32(in_w) / f32(new_unpad_w)
        max_sy: f32 = f32(in_h - 1)
        max_sx: f32 = f32(in_w - 1)

        # Precompute horizontal bilinear LUT once (O(new_unpad_w) instead of O(H*W))
        for plx in range(0, new_unpad_w):
            if same_size == 1:
                scx: i64 = plx
                if scx >= in_w:
                    scx = in_w - 1
                sx0_lut[plx] = i32(scx)
                sx1_lut[plx] = i32(scx)
                wx_lut[plx] = zero_f
            else:
                sxf: f32 = (f32(plx) + half_f) * sx_scale - half_f
                if sxf < zero_f:
                    sxf = zero_f
                if sxf > max_sx:
                    sxf = max_sx
                lsx0: i64 = i64(sxf)
                if lsx0 < 0:
                    lsx0 = 0
                if lsx0 >= in_w:
                    lsx0 = in_w - 1
                lsx1: i64 = lsx0 + 1
                if lsx1 >= in_w:
                    lsx1 = in_w - 1
                sx0_lut[plx] = i32(lsx0)
                sx1_lut[plx] = i32(lsx1)
                wx_lut[plx] = sxf - f32(lsx0)

        for y in prange(0, out_h):
            if y < top or y >= y_end:
                for x in range(0, out_w):
                    out[0, y, x] = pad_r
                    out[1, y, x] = pad_g
                    out[2, y, x] = pad_b
            else:
                for x in range(0, left):
                    out[0, y, x] = pad_r
                    out[1, y, x] = pad_g
                    out[2, y, x] = pad_b
                for x in range(x_end, out_w):
                    out[0, y, x] = pad_r
                    out[1, y, x] = pad_g
                    out[2, y, x] = pad_b

                ly: i64 = y - top
                if same_size == 1:
                    sy_c: i64 = ly
                    if sy_c < 0:
                        sy_c = 0
                    if sy_c >= in_h:
                        sy_c = in_h - 1
                    if bgr_to_rgb != 0:
                        for lx in range(0, new_unpad_w):
                            sx_c: i64 = lx
                            if sx_c >= in_w:
                                sx_c = in_w - 1
                            ox: i64 = left + lx
                            if ox >= 0 and ox < out_w:
                                out[0, y, ox] = f32(src[sy_c, sx_c, 2]) * scale_r + bias_r
                                out[1, y, ox] = f32(src[sy_c, sx_c, 1]) * scale_g + bias_g
                                out[2, y, ox] = f32(src[sy_c, sx_c, 0]) * scale_b + bias_b
                    else:
                        for lx in range(0, new_unpad_w):
                            sx_c: i64 = lx
                            if sx_c >= in_w:
                                sx_c = in_w - 1
                            ox: i64 = left + lx
                            if ox >= 0 and ox < out_w:
                                out[0, y, ox] = f32(src[sy_c, sx_c, 0]) * scale_r + bias_r
                                out[1, y, ox] = f32(src[sy_c, sx_c, 1]) * scale_g + bias_g
                                out[2, y, ox] = f32(src[sy_c, sx_c, 2]) * scale_b + bias_b
                else:
                    syf: f32 = (f32(ly) + half_f) * sy_scale - half_f
                    if syf < zero_f:
                        syf = zero_f
                    if syf > max_sy:
                        syf = max_sy
                    sy0: i64 = i64(syf)
                    if sy0 < 0:
                        sy0 = 0
                    if sy0 >= in_h:
                        sy0 = in_h - 1
                    sy1: i64 = sy0 + 1
                    if sy1 >= in_h:
                        sy1 = in_h - 1
                    wy: f32 = syf - f32(sy0)

                    if bgr_to_rgb != 0:
                        for lx in range(0, new_unpad_w):
                            sx0: i64 = i64(sx0_lut[lx])
                            sx1: i64 = i64(sx1_lut[lx])
                            ox: i64 = left + lx
                            if sx0 >= 0 and sx0 < in_w and sx1 >= 0 and sx1 < in_w and ox >= 0 and ox < out_w:
                                wx: f32 = wx_lut[lx]
                                s00_0: f32 = f32(src[sy0, sx0, 0])
                                s01_0: f32 = f32(src[sy0, sx1, 0])
                                s10_0: f32 = f32(src[sy1, sx0, 0])
                                s11_0: f32 = f32(src[sy1, sx1, 0])
                                t0: f32 = s00_0 + wx * (s01_0 - s00_0)
                                b0: f32 = s10_0 + wx * (s11_0 - s10_0)
                                v0: f32 = t0 + wy * (b0 - t0)

                                s00_1: f32 = f32(src[sy0, sx0, 1])
                                s01_1: f32 = f32(src[sy0, sx1, 1])
                                s10_1: f32 = f32(src[sy1, sx0, 1])
                                s11_1: f32 = f32(src[sy1, sx1, 1])
                                t1: f32 = s00_1 + wx * (s01_1 - s00_1)
                                b1: f32 = s10_1 + wx * (s11_1 - s10_1)
                                v1: f32 = t1 + wy * (b1 - t1)

                                s00_2: f32 = f32(src[sy0, sx0, 2])
                                s01_2: f32 = f32(src[sy0, sx1, 2])
                                s10_2: f32 = f32(src[sy1, sx0, 2])
                                s11_2: f32 = f32(src[sy1, sx1, 2])
                                t2: f32 = s00_2 + wx * (s01_2 - s00_2)
                                b2: f32 = s10_2 + wx * (s11_2 - s10_2)
                                v2: f32 = t2 + wy * (b2 - t2)

                                out[0, y, ox] = v2 * scale_r + bias_r
                                out[1, y, ox] = v1 * scale_g + bias_g
                                out[2, y, ox] = v0 * scale_b + bias_b
                    else:
                        for lx in range(0, new_unpad_w):
                            sx0: i64 = i64(sx0_lut[lx])
                            sx1: i64 = i64(sx1_lut[lx])
                            ox: i64 = left + lx
                            if sx0 >= 0 and sx0 < in_w and sx1 >= 0 and sx1 < in_w and ox >= 0 and ox < out_w:
                                wx: f32 = wx_lut[lx]
                                s00_0: f32 = f32(src[sy0, sx0, 0])
                                s01_0: f32 = f32(src[sy0, sx1, 0])
                                s10_0: f32 = f32(src[sy1, sx0, 0])
                                s11_0: f32 = f32(src[sy1, sx1, 0])
                                t0: f32 = s00_0 + wx * (s01_0 - s00_0)
                                b0: f32 = s10_0 + wx * (s11_0 - s10_0)
                                v0: f32 = t0 + wy * (b0 - t0)

                                s00_1: f32 = f32(src[sy0, sx0, 1])
                                s01_1: f32 = f32(src[sy0, sx1, 1])
                                s10_1: f32 = f32(src[sy1, sx0, 1])
                                s11_1: f32 = f32(src[sy1, sx1, 1])
                                t1: f32 = s00_1 + wx * (s01_1 - s00_1)
                                b1: f32 = s10_1 + wx * (s11_1 - s10_1)
                                v1: f32 = t1 + wy * (b1 - t1)

                                s00_2: f32 = f32(src[sy0, sx0, 2])
                                s01_2: f32 = f32(src[sy0, sx1, 2])
                                s10_2: f32 = f32(src[sy1, sx0, 2])
                                s11_2: f32 = f32(src[sy1, sx1, 2])
                                t2: f32 = s00_2 + wx * (s01_2 - s00_2)
                                b2: f32 = s10_2 + wx * (s11_2 - s10_2)
                                v2: f32 = t2 + wy * (b2 - t2)

                                out[0, y, ox] = v0 * scale_r + bias_r
                                out[1, y, ox] = v1 * scale_g + bias_g
                                out[2, y, ox] = v2 * scale_b + bias_b
        return out_h * out_w

    return stdlib_yolo_letterbox_bgr2rgb_chw_norm_f32


def yolo_letterbox_bgr2rgb_chw_norm_f32(
    img_hwc: Any,
    out_h: int,
    out_w: int,
    new_unpad_h: int,
    new_unpad_w: int,
    top: int,
    left: int,
    pad_value: int = 114,
    bgr_to_rgb: bool = True,
    mean: PyTuple[float, float, float] = (0.0, 0.0, 0.0),
    std: PyTuple[float, float, float] = (1.0, 1.0, 1.0),
    out: Optional[Any] = None,
) -> Any:
    """Single-pass fused YOLO LetterBox + BGR->RGB + HWC->CHW + `/255` + `(x - mean) / std`."""
    if np is None:
        raise ImportError("yolo_letterbox_bgr2rgb_chw_norm_f32 requires numpy")
    src = np.ascontiguousarray(img_hwc, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 image, got shape {src.shape}")
    oh, ow = int(out_h), int(out_w)
    uh, uw = int(new_unpad_h), int(new_unpad_w)
    tp, lf = int(top), int(left)
    if oh < 1 or ow < 1 or uh < 1 or uw < 1 or tp < 0 or lf < 0 or tp + uh > oh or lf + uw > ow:
        raise ValueError(f"Invalid letterbox geometry: out=({oh},{ow}), unpad=({uh},{uw}), top={tp}, left={lf}")
    sr, sg, sb = float(std[0]), float(std[1]), float(std[2])
    mr, mg, mb = float(mean[0]), float(mean[1]), float(mean[2])
    if sr == 0.0 or sg == 0.0 or sb == 0.0:
        raise ValueError("std components must be non-zero")
    scale_r = 1.0 / (255.0 * sr)
    scale_g = 1.0 / (255.0 * sg)
    scale_b = 1.0 / (255.0 * sb)
    bias_r = -mr / sr
    bias_g = -mg / sg
    bias_b = -mb / sb
    pv = float(pad_value)
    pad_r = pv * scale_r + bias_r
    pad_g = pv * scale_g + bias_g
    pad_b = pv * scale_b + bias_b
    out_shape = (3, oh, ow)
    if out is None:
        oa = np.empty(out_shape, dtype=np.float32)
    else:
        if not (
            isinstance(out, np.ndarray)
            and out.dtype == np.float32
            and out.shape == out_shape
            and out.flags.c_contiguous
            and out.flags.writeable
        ):
            raise ValueError(f"out must be writable C-contiguous float32 ndarray of shape {out_shape}")
        oa = out
    lws = getattr(_VISION_TLS, "lb_ws", None)
    if lws is None or lws[0] < uw or uw > 4096:
        cap = max(uw, 640) if uw <= 4096 else uw
        lws_new = (cap, np.empty(cap, dtype=np.int32), np.empty(cap, dtype=np.int32), np.empty(cap, dtype=np.float32))
        if uw <= 4096:
            _VISION_TLS.lb_ws = lws_new
        lws = lws_new
    get_yolo_letterbox_bgr2rgb_chw_norm_f32()(
        src,
        oa,
        lws[1][:uw],
        lws[2][:uw],
        lws[3][:uw],
        uh,
        uw,
        tp,
        lf,
        pad_r,
        pad_g,
        pad_b,
        1 if bgr_to_rgb else 0,
        scale_r,
        scale_g,
        scale_b,
        bias_r,
        bias_g,
        bias_b,
    )
    return oa


@lru_cache(maxsize=1)
def get_random_hsv_bgr_u8() -> Any:
    """Verified single-pass `prange` in-place BGR->HSV->LUT->BGR augmentation (zero scratch buffers)."""

    @verified
    def stdlib_random_hsv_bgr_u8(
        img: MutSlice3D[u8],
        lut_h: Slice[u8],
        lut_s: Slice[u8],
        lut_v: Slice[u8],
    ) -> i64:
        requires(dim0(img) >= 1)
        requires(dim1(img) >= 1)
        requires(dim2(img) == 3)
        requires(dim0(img) <= 16384)
        requires(dim1(img) <= 16384)
        requires(len(lut_h) == 256)
        requires(len(lut_s) == 256)
        requires(len(lut_v) == 256)
        ensures(result >= 1)

        h_dim: i64 = dim0(img)
        w_dim: i64 = dim1(img)
        half_f: f32 = f32(0.5)
        inv30: f32 = f32(1.0 / 30.0)
        inv255: f32 = f32(1.0 / 255.0)
        c255: f32 = f32(255.0)
        c30: f32 = f32(30.0)
        c60: f32 = f32(60.0)
        c120: f32 = f32(120.0)
        one_f: f32 = f32(1.0)

        for y in prange(0, h_dim):
            for x in range(0, w_dim):
                b: i64 = i64(img[y, x, 0])
                g: i64 = i64(img[y, x, 1])
                r: i64 = i64(img[y, x, 2])
                vmax: i64 = b
                if g > vmax:
                    vmax = g
                if r > vmax:
                    vmax = r
                vmin: i64 = b
                if g < vmin:
                    vmin = g
                if r < vmin:
                    vmin = r
                diff: i64 = vmax - vmin

                sv: i64 = 0
                if vmax > 0:
                    sv = i64(c255 * f32(diff) / f32(vmax) + half_f)
                if sv < 0:
                    sv = 0
                if sv > 255:
                    sv = 255

                hv: i64 = 0
                if diff > 0:
                    hf_raw: f32 = f32(0.0)
                    if vmax == r:
                        hf_raw = c30 * f32(g - b) / f32(diff)
                    elif vmax == g:
                        hf_raw = c60 + c30 * f32(b - r) / f32(diff)
                    else:
                        hf_raw = c120 + c30 * f32(r - g) / f32(diff)
                    if hf_raw < f32(0.0):
                        hf_raw = hf_raw + f32(180.0)
                    hv = i64(hf_raw + half_f)
                    if hv >= 180:
                        hv = hv - 180
                    if hv < 0:
                        hv = 0
                    if hv > 179:
                        hv = 179

                if vmax < 0:
                    vmax = 0
                if vmax > 255:
                    vmax = 255
                h2: i64 = i64(lut_h[hv])
                s2: i64 = i64(lut_s[sv])
                v2: i64 = i64(lut_v[vmax])

                vf: f32 = f32(v2)
                if s2 == 0:
                    out_b: i64 = v2
                    out_g: i64 = v2
                    out_r: i64 = v2
                    if out_b < 0:
                        out_b = 0
                    if out_b > 255:
                        out_b = 255
                    img[y, x, 0] = u8(out_b)
                    img[y, x, 1] = u8(out_b)
                    img[y, x, 2] = u8(out_b)
                else:
                    hf: f32 = f32(h2) * inv30
                    sector: i64 = i64(hf)
                    if sector >= 6:
                        sector = sector - 6
                    if sector < 0:
                        sector = 0
                    frac: f32 = hf - f32(sector)
                    sf: f32 = f32(s2) * inv255
                    pf: f32 = vf * (one_f - sf)
                    qf: f32 = vf * (one_f - sf * frac)
                    tf: f32 = vf * (one_f - sf * (one_f - frac))
                    bf: f32 = pf
                    gf: f32 = tf
                    rf: f32 = vf
                    if sector == 1:
                        bf = pf
                        gf = vf
                        rf = qf
                    elif sector == 2:
                        bf = tf
                        gf = vf
                        rf = pf
                    elif sector == 3:
                        bf = vf
                        gf = qf
                        rf = pf
                    elif sector == 4:
                        bf = vf
                        gf = pf
                        rf = tf
                    elif sector == 5:
                        bf = qf
                        gf = pf
                        rf = vf
                    ob: i64 = i64(bf + half_f)
                    og: i64 = i64(gf + half_f)
                    or_: i64 = i64(rf + half_f)
                    if ob < 0:
                        ob = 0
                    if ob > 255:
                        ob = 255
                    if og < 0:
                        og = 0
                    if og > 255:
                        og = 255
                    if or_ < 0:
                        or_ = 0
                    if or_ > 255:
                        or_ = 255
                    img[y, x, 0] = u8(ob)
                    img[y, x, 1] = u8(og)
                    img[y, x, 2] = u8(or_)
        return h_dim * w_dim

    return stdlib_random_hsv_bgr_u8


def random_hsv_bgr_u8(
    img_bgr: Any,
    lut_hue: Any,
    lut_sat: Any,
    lut_val: Any,
    inplace: bool = True,
) -> Any:
    """Single-pass fused BGR->HSV->LUT->BGR augmentation matching Ultralytics `RandomHSV`."""
    if np is None:
        raise ImportError("random_hsv_bgr_u8 requires numpy")
    if inplace and isinstance(img_bgr, np.ndarray) and img_bgr.dtype == np.uint8 and img_bgr.flags.c_contiguous and img_bgr.flags.writeable:
        arr = img_bgr
    else:
        arr = np.ascontiguousarray(img_bgr, dtype=np.uint8).copy()
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 BGR image, got shape {arr.shape}")
    lh = np.ascontiguousarray(lut_hue, dtype=np.uint8).ravel()
    ls = np.ascontiguousarray(lut_sat, dtype=np.uint8).ravel()
    lv = np.ascontiguousarray(lut_val, dtype=np.uint8).ravel()
    if lh.size != 256 or ls.size != 256 or lv.size != 256:
        raise ValueError("lut_hue, lut_sat, lut_val must each have length 256")
    get_random_hsv_bgr_u8()(arr, lh, ls, lv)
    return arr


@lru_cache(maxsize=1)
def get_nms_xyxy_f32() -> Any:
    """Verified O(N) stable LSD-radix sort + greedy xyxy NMS matching `torchvision.ops.nms`."""

    @verified
    def stdlib_nms_xyxy_f32(
        boxes: Slice2D[f32],
        scores: Slice[f32],
        iou_threshold: f32,
        keys_a: MutSlice[i64],
        keys_b: MutSlice[i64],
        order: MutSlice[i64],
        order_tmp: MutSlice[i64],
        sx1: MutSlice[f32],
        sy1: MutSlice[f32],
        sx2: MutSlice[f32],
        sy2: MutSlice[f32],
        sarea: MutSlice[f32],
        suppressed: MutSlice[u8],
        out_keep: MutSlice[i64],
    ) -> i64:
        requires(rows(boxes) >= 1)
        requires(rows(boxes) <= 200000)
        requires(cols(boxes) == 4)
        requires(len(scores) == rows(boxes))
        requires(len(keys_a) == rows(boxes))
        requires(len(keys_b) == rows(boxes))
        requires(len(order) == rows(boxes))
        requires(len(order_tmp) == rows(boxes))
        requires(len(sx1) == rows(boxes))
        requires(len(sy1) == rows(boxes))
        requires(len(sx2) == rows(boxes))
        requires(len(sy2) == rows(boxes))
        requires(len(sarea) == rows(boxes))
        requires(len(suppressed) == rows(boxes))
        requires(len(out_keep) == rows(boxes))
        requires(finite(boxes))
        requires(finite(scores))
        requires(finite(iou_threshold))
        ensures(result >= 0)
        ensures(result <= rows(boxes))

        n: i64 = rows(boxes)
        c0: LocalArray[i32, 256] = local_array(i32, 256)
        c1: LocalArray[i32, 256] = local_array(i32, 256)
        c2: LocalArray[i32, 256] = local_array(i32, 256)
        c3: LocalArray[i32, 256] = local_array(i32, 256)
        for b in range(0, 256):
            c0[b] = i32(0)
            c1[b] = i32(0)
            c2[b] = i32(0)
            c3[b] = i32(0)

        for i in range(0, n):
            u: i64 = i64(f32_to_u32(scores[i]))
            k: i64 = u ^ 2147483648
            if (u & 2147483648) != 0:
                k = u ^ 4294967295
            k = k ^ 4294967295
            keys_a[i] = k
            order[i] = i
            suppressed[i] = u8(0)
            b0: i64 = k & 255
            b1: i64 = (k >> 8) & 255
            b2: i64 = (k >> 16) & 255
            b3: i64 = (k >> 24) & 255
            if b0 >= 0 and b0 < 256:
                c0[b0] = c0[b0] + i32(1)
            if b1 >= 0 and b1 < 256:
                c1[b1] = c1[b1] + i32(1)
            if b2 >= 0 and b2 < 256:
                c2[b2] = c2[b2] + i32(1)
            if b3 >= 0 and b3 < 256:
                c3[b3] = c3[b3] + i32(1)

        s0: i32 = i32(0)
        s1: i32 = i32(0)
        s2: i32 = i32(0)
        s3: i32 = i32(0)
        for b in range(0, 256):
            t0: i32 = c0[b]
            c0[b] = s0
            s0 = s0 + t0
            t1: i32 = c1[b]
            c1[b] = s1
            s1 = s1 + t1
            t2: i32 = c2[b]
            c2[b] = s2
            s2 = s2 + t2
            t3: i32 = c3[b]
            c3[b] = s3
            s3 = s3 + t3

        for i in range(0, n):
            kv: i64 = keys_a[i]
            bi: i64 = kv & 255
            if bi >= 0 and bi < 256:
                pos: i64 = i64(c0[bi])
                c0[bi] = c0[bi] + i32(1)
                if pos >= 0 and pos < n:
                    keys_b[pos] = kv
                    order_tmp[pos] = order[i]

        for i in range(0, n):
            kv: i64 = keys_b[i]
            bi: i64 = (kv >> 8) & 255
            if bi >= 0 and bi < 256:
                pos: i64 = i64(c1[bi])
                c1[bi] = c1[bi] + i32(1)
                if pos >= 0 and pos < n:
                    keys_a[pos] = kv
                    order[pos] = order_tmp[i]

        for i in range(0, n):
            kv: i64 = keys_a[i]
            bi: i64 = (kv >> 16) & 255
            if bi >= 0 and bi < 256:
                pos: i64 = i64(c2[bi])
                c2[bi] = c2[bi] + i32(1)
                if pos >= 0 and pos < n:
                    keys_b[pos] = kv
                    order_tmp[pos] = order[i]

        for i in range(0, n):
            kv: i64 = keys_b[i]
            bi: i64 = (kv >> 24) & 255
            if bi >= 0 and bi < 256:
                pos: i64 = i64(c3[bi])
                c3[bi] = c3[bi] + i32(1)
                if pos >= 0 and pos < n:
                    keys_a[pos] = kv
                    order[pos] = order_tmp[i]

        for i in range(0, n):
            idx: i64 = order[i]
            if idx >= 0 and idx < n:
                x1: f32 = boxes[idx, 0]
                y1: f32 = boxes[idx, 1]
                x2: f32 = boxes[idx, 2]
                y2: f32 = boxes[idx, 3]
                sx1[i] = x1
                sy1[i] = y1
                sx2[i] = x2
                sy2[i] = y2
                sarea[i] = (x2 - x1) * (y2 - y1)
            else:
                sx1[i] = f32(0.0)
                sy1[i] = f32(0.0)
                sx2[i] = f32(0.0)
                sy2[i] = f32(0.0)
                sarea[i] = f32(0.0)

        zero_f: f32 = f32(0.0)
        n_kept: i64 = 0
        for i in range(0, n):
            if suppressed[i] == u8(0):
                if n_kept >= 0 and n_kept < n:
                    out_keep[n_kept] = order[i]
                    n_kept += 1
                x1i: f32 = sx1[i]
                y1i: f32 = sy1[i]
                x2i: f32 = sx2[i]
                y2i: f32 = sy2[i]
                ai: f32 = sarea[i]
                for j in range(i + 1, n):
                    if suppressed[j] == u8(0):
                        ix1: f32 = x1i
                        if sx1[j] > ix1:
                            ix1 = sx1[j]
                        iy1: f32 = y1i
                        if sy1[j] > iy1:
                            iy1 = sy1[j]
                        ix2: f32 = x2i
                        if sx2[j] < ix2:
                            ix2 = sx2[j]
                        iy2: f32 = y2i
                        if sy2[j] < iy2:
                            iy2 = sy2[j]
                        w: f32 = ix2 - ix1
                        if w > zero_f:
                            h: f32 = iy2 - iy1
                            if h > zero_f:
                                inter: f32 = w * h
                                union_d: f64 = f64(ai + sarea[j] - inter)
                                if union_d > 0.0:
                                    if f64(inter) / union_d > f64(iou_threshold):
                                        suppressed[j] = u8(1)
        return n_kept

    return stdlib_nms_xyxy_f32


def nms_xyxy_f32(boxes: Any, scores: Any, iou_threshold: float) -> Any:
    """Verified O(N) stable radix-sort + greedy xyxy NMS matching `torchvision.ops.nms` & `TorchNMS.nms`."""
    if np is None:
        raise ImportError("nms_xyxy_f32 requires numpy")
    b = np.ascontiguousarray(boxes, dtype=np.float32)
    s = np.ascontiguousarray(scores, dtype=np.float32).ravel()
    if b.ndim != 2 or b.shape[1] != 4:
        raise ValueError(f"Expected (N, 4) boxes, got shape {b.shape}")
    n = int(b.shape[0])
    if s.shape[0] != n:
        raise ValueError(f"scores length {s.shape[0]} != boxes count {n}")
    if n == 0:
        return np.empty(0, dtype=np.int64)
    ws = getattr(_VISION_TLS, "nms_ws", None)
    if ws is None or ws[0] < n or n > 16384:
        cap = max(n, 256) if n <= 16384 else n
        ws_new = (
            cap,
            np.empty(cap, dtype=np.int64),
            np.empty(cap, dtype=np.int64),
            np.empty(cap, dtype=np.int64),
            np.empty(cap, dtype=np.int64),
            np.empty(cap, dtype=np.float32),
            np.empty(cap, dtype=np.float32),
            np.empty(cap, dtype=np.float32),
            np.empty(cap, dtype=np.float32),
            np.empty(cap, dtype=np.float32),
            np.empty(cap, dtype=np.uint8),
            np.empty(cap, dtype=np.int64),
        )
        if n <= 16384:
            _VISION_TLS.nms_ws = ws_new
        ws = ws_new
    keys_a = ws[1][:n]
    keys_b = ws[2][:n]
    order = ws[3][:n]
    order_tmp = ws[4][:n]
    sx1 = ws[5][:n]
    sy1 = ws[6][:n]
    sx2 = ws[7][:n]
    sy2 = ws[8][:n]
    sarea = ws[9][:n]
    suppressed = ws[10][:n]
    out_keep = ws[11][:n]
    k = int(
        get_nms_xyxy_f32()(
            b,
            s,
            float(iou_threshold),
            keys_a,
            keys_b,
            order,
            order_tmp,
            sx1,
            sy1,
            sx2,
            sy2,
            sarea,
            suppressed,
            out_keep,
        )
    )
    return out_keep[:k].copy()


@lru_cache(maxsize=1)
def get_rotated_nms_probiou_f32() -> Any:
    """Verified OBB greedy ProbIoU NMS matching Ultralytics `batch_probiou` without O(N^2) matrix allocs."""

    @verified
    def stdlib_rotated_nms_probiou_f32(
        xywhr: Slice2D[f32],
        scores: Slice[f32],
        iou_threshold: f32,
        keys_a: MutSlice[i64],
        keys_b: MutSlice[i64],
        order: MutSlice[i64],
        order_tmp: MutSlice[i64],
        scx: MutSlice[f32],
        scy: MutSlice[f32],
        sa: MutSlice[f32],
        sb: MutSlice[f32],
        sc: MutSlice[f32],
        sdet: MutSlice[f32],
        suppressed: MutSlice[u8],
        out_keep: MutSlice[i64],
    ) -> i64:
        requires(rows(xywhr) >= 1)
        requires(rows(xywhr) <= 100000)
        requires(cols(xywhr) == 5)
        requires(len(scores) == rows(xywhr))
        requires(len(keys_a) == rows(xywhr))
        requires(len(keys_b) == rows(xywhr))
        requires(len(order) == rows(xywhr))
        requires(len(order_tmp) == rows(xywhr))
        requires(len(scx) == rows(xywhr))
        requires(len(scy) == rows(xywhr))
        requires(len(sa) == rows(xywhr))
        requires(len(sb) == rows(xywhr))
        requires(len(sc) == rows(xywhr))
        requires(len(sdet) == rows(xywhr))
        requires(len(suppressed) == rows(xywhr))
        requires(len(out_keep) == rows(xywhr))
        requires(finite(xywhr))
        requires(finite(scores))
        requires(finite(iou_threshold))
        ensures(result >= 0)
        ensures(result <= rows(xywhr))

        n: i64 = rows(xywhr)
        c0: LocalArray[i32, 256] = local_array(i32, 256)
        c1: LocalArray[i32, 256] = local_array(i32, 256)
        c2: LocalArray[i32, 256] = local_array(i32, 256)
        c3: LocalArray[i32, 256] = local_array(i32, 256)
        for b in range(0, 256):
            c0[b] = i32(0)
            c1[b] = i32(0)
            c2[b] = i32(0)
            c3[b] = i32(0)

        for i in range(0, n):
            u: i64 = i64(f32_to_u32(scores[i]))
            k: i64 = u ^ 2147483648
            if (u & 2147483648) != 0:
                k = u ^ 4294967295
            k = k ^ 4294967295
            keys_a[i] = k
            order[i] = i
            suppressed[i] = u8(0)
            b0: i64 = k & 255
            b1: i64 = (k >> 8) & 255
            b2: i64 = (k >> 16) & 255
            b3: i64 = (k >> 24) & 255
            if b0 >= 0 and b0 < 256:
                c0[b0] = c0[b0] + i32(1)
            if b1 >= 0 and b1 < 256:
                c1[b1] = c1[b1] + i32(1)
            if b2 >= 0 and b2 < 256:
                c2[b2] = c2[b2] + i32(1)
            if b3 >= 0 and b3 < 256:
                c3[b3] = c3[b3] + i32(1)

        s0: i32 = i32(0)
        s1: i32 = i32(0)
        s2: i32 = i32(0)
        s3: i32 = i32(0)
        for b in range(0, 256):
            t0: i32 = c0[b]
            c0[b] = s0
            s0 = s0 + t0
            t1: i32 = c1[b]
            c1[b] = s1
            s1 = s1 + t1
            t2: i32 = c2[b]
            c2[b] = s2
            s2 = s2 + t2
            t3: i32 = c3[b]
            c3[b] = s3
            s3 = s3 + t3

        for i in range(0, n):
            kv: i64 = keys_a[i]
            bi: i64 = kv & 255
            if bi >= 0 and bi < 256:
                pos: i64 = i64(c0[bi])
                c0[bi] = c0[bi] + i32(1)
                if pos >= 0 and pos < n:
                    keys_b[pos] = kv
                    order_tmp[pos] = order[i]

        for i in range(0, n):
            kv: i64 = keys_b[i]
            bi: i64 = (kv >> 8) & 255
            if bi >= 0 and bi < 256:
                pos: i64 = i64(c1[bi])
                c1[bi] = c1[bi] + i32(1)
                if pos >= 0 and pos < n:
                    keys_a[pos] = kv
                    order[pos] = order_tmp[i]

        for i in range(0, n):
            kv: i64 = keys_a[i]
            bi: i64 = (kv >> 16) & 255
            if bi >= 0 and bi < 256:
                pos: i64 = i64(c2[bi])
                c2[bi] = c2[bi] + i32(1)
                if pos >= 0 and pos < n:
                    keys_b[pos] = kv
                    order_tmp[pos] = order[i]

        for i in range(0, n):
            kv: i64 = keys_b[i]
            bi: i64 = (kv >> 24) & 255
            if bi >= 0 and bi < 256:
                pos: i64 = i64(c3[bi])
                c3[bi] = c3[bi] + i32(1)
                if pos >= 0 and pos < n:
                    keys_a[pos] = kv
                    order[pos] = order_tmp[i]

        inv12: f32 = f32(1.0 / 12.0)
        for i in range(0, n):
            idx: i64 = order[i]
            if idx >= 0 and idx < n:
                cx: f32 = xywhr[idx, 0]
                cy: f32 = xywhr[idx, 1]
                w: f32 = xywhr[idx, 2]
                h: f32 = xywhr[idx, 3]
                ang: f32 = xywhr[idx, 4]
                a0: f32 = w * w * inv12
                hh: f32 = h * h * inv12
                cs: f32 = f32(cos(f64(ang)))
                sn: f32 = f32(sin(f64(ang)))
                cs2: f32 = cs * cs
                sn2: f32 = sn * sn
                av: f32 = a0 * cs2 + hh * sn2
                bv: f32 = a0 * sn2 + hh * cs2
                cv: f32 = (a0 - hh) * cs * sn
                dv: f32 = av * bv - cv * cv
                if dv < f32(0.0):
                    dv = f32(0.0)
                sd: f32 = f32(0.0)
                dv_d: f64 = f64(dv)
                if dv_d > 0.0:
                    sd = f32(sqrt(dv_d))
                scx[i] = cx
                scy[i] = cy
                sa[i] = av
                sb[i] = bv
                sc[i] = cv
                sdet[i] = sd
            else:
                scx[i] = f32(0.0)
                scy[i] = f32(0.0)
                sa[i] = f32(0.0)
                sb[i] = f32(0.0)
                sc[i] = f32(0.0)
                sdet[i] = f32(0.0)

        eps: f32 = f32(1e-7)
        half_f: f32 = f32(0.5)
        one_f: f32 = f32(1.0)
        cap80: f32 = f32(80.0)
        bd_max: f64 = 100.0
        if iou_threshold > f32(0.0) and iou_threshold < f32(1.0):
            om: f64 = 1.0 - f64(iou_threshold)
            arg_e: f64 = 1.0 - om * om + 1e-7
            if arg_e > 1e-12:
                bd_max = -log(arg_e) + 0.05
        n_kept: i64 = 0
        for i in range(0, n):
            if suppressed[i] == u8(0):
                if n_kept >= 0 and n_kept < n:
                    out_keep[n_kept] = order[i]
                    n_kept += 1
                x1: f32 = scx[i]
                y1: f32 = scy[i]
                a1: f32 = sa[i]
                bi1: f32 = sb[i]
                c1v: f32 = sc[i]
                si1: f32 = sdet[i]
                for j in range(i + 1, n):
                    if suppressed[j] == u8(0):
                        dx: f32 = x1 - scx[j]
                        dy: f32 = y1 - scy[j]
                        asum: f32 = a1 + sa[j]
                        bsum: f32 = bi1 + sb[j]
                        csum: f32 = c1v + sc[j]
                        det_raw: f32 = asum * bsum - csum * csum
                        if det_raw < f32(0.0):
                            det_raw = f32(0.0)
                        denom_d: f64 = f64(det_raw) + 1e-7
                        if denom_d > 1e-12:
                            t12_d: f64 = (
                                f64(asum * dy * dy + bsum * dx * dx) * 0.25
                                - f64(csum * dx * dy) * 0.5
                            ) / denom_d
                            if t12_d <= bd_max:
                                term1: f32 = f32((f64(asum * dy * dy + bsum * dx * dx) / denom_d) * 0.25)
                                term2: f32 = f32((f64(csum * dx * dy) / denom_d) * (-0.5))
                                den3_d: f64 = 4.0 * f64(si1 * sdet[j]) + 1e-7
                                t3_d: f64 = 0.0
                                if den3_d > 1e-12:
                                    t3_d = f64(det_raw) / den3_d + 1e-7
                                term3: f32 = f32(0.0)
                                if t3_d > 1e-12:
                                    term3 = half_f * f32(log(t3_d))
                                bd: f32 = term1 + term2 + term3
                                if bd < eps:
                                    bd = eps
                                if bd > cap80:
                                    bd = cap80
                                hd_d: f64 = 1.0 - exp(f64(-bd)) + 1e-7
                                hd_s: f32 = f32(0.0)
                                if hd_d > 0.0:
                                    hd_s = f32(sqrt(hd_d))
                                iou: f32 = one_f - hd_s
                                if iou > iou_threshold:
                                    suppressed[j] = u8(1)
        return n_kept

    return stdlib_rotated_nms_probiou_f32


def rotated_nms_probiou_f32(xywhr: Any, scores: Any, iou_threshold: float) -> Any:
    """Verified OBB greedy ProbIoU NMS matching Ultralytics `batch_probiou` with O(N) memory."""
    if np is None:
        raise ImportError("rotated_nms_probiou_f32 requires numpy")
    b = np.ascontiguousarray(xywhr, dtype=np.float32)
    s = np.ascontiguousarray(scores, dtype=np.float32).ravel()
    if b.ndim != 2 or b.shape[1] != 5:
        raise ValueError(f"Expected (N, 5) xywhr boxes, got shape {b.shape}")
    n = int(b.shape[0])
    if s.shape[0] != n:
        raise ValueError(f"scores length {s.shape[0]} != boxes count {n}")
    if n == 0:
        return np.empty(0, dtype=np.int64)
    ws = getattr(_VISION_TLS, "rnms_ws", None)
    if ws is None or ws[0] < n or n > 16384:
        cap = max(n, 256) if n <= 16384 else n
        ws_new = (
            cap,
            np.empty(cap, dtype=np.int64),
            np.empty(cap, dtype=np.int64),
            np.empty(cap, dtype=np.int64),
            np.empty(cap, dtype=np.int64),
            np.empty(cap, dtype=np.float32),
            np.empty(cap, dtype=np.float32),
            np.empty(cap, dtype=np.float32),
            np.empty(cap, dtype=np.float32),
            np.empty(cap, dtype=np.float32),
            np.empty(cap, dtype=np.float32),
            np.empty(cap, dtype=np.uint8),
            np.empty(cap, dtype=np.int64),
        )
        if n <= 16384:
            _VISION_TLS.rnms_ws = ws_new
        ws = ws_new
    keys_a = ws[1][:n]
    keys_b = ws[2][:n]
    order = ws[3][:n]
    order_tmp = ws[4][:n]
    scx = ws[5][:n]
    scy = ws[6][:n]
    sa = ws[7][:n]
    sb = ws[8][:n]
    sc = ws[9][:n]
    sdet = ws[10][:n]
    suppressed = ws[11][:n]
    out_keep = ws[12][:n]
    k = int(
        get_rotated_nms_probiou_f32()(
            b,
            s,
            float(iou_threshold),
            keys_a,
            keys_b,
            order,
            order_tmp,
            scx,
            scy,
            sa,
            sb,
            sc,
            sdet,
            suppressed,
            out_keep,
        )
    )
    return out_keep[:k].copy()


@lru_cache(maxsize=1)
def get_box_iou_matrix_f32() -> Any:
    """Verified parallel pairwise `(N, 4) x (M, 4)` xyxy IoU matrix (`f32`) with zero temporary broadcasts."""

    @verified
    def stdlib_box_iou_matrix_f32(
        boxes_a: Slice2D[f32],
        boxes_b: Slice2D[f32],
        area_b_buf: MutSlice[f32],
        out_iou: MutSlice2D[f32],
    ) -> i64:
        requires(rows(boxes_a) >= 1 and rows(boxes_a) <= 65536)
        requires(cols(boxes_a) == 4)
        requires(rows(boxes_b) >= 1 and rows(boxes_b) <= 65536)
        requires(cols(boxes_b) == 4)
        requires(len(area_b_buf) == rows(boxes_b))
        requires(rows(out_iou) == rows(boxes_a))
        requires(cols(out_iou) == rows(boxes_b))
        requires(finite(boxes_a))
        requires(finite(boxes_b))
        na: i64 = rows(boxes_a)
        nb: i64 = rows(boxes_b)
        zero: f32 = f32(0.0)
        for j in range(0, nb):
            bw: f32 = boxes_b[j, 2] - boxes_b[j, 0]
            bh: f32 = boxes_b[j, 3] - boxes_b[j, 1]
            ab: f32 = zero
            if bw > zero and bh > zero:
                ab = bw * bh
            area_b_buf[j] = ab
        for i in prange(0, na):
            ax1: f32 = boxes_a[i, 0]
            ay1: f32 = boxes_a[i, 1]
            ax2: f32 = boxes_a[i, 2]
            ay2: f32 = boxes_a[i, 3]
            aw: f32 = ax2 - ax1
            ah: f32 = ay2 - ay1
            area_a: f32 = zero
            if aw > zero and ah > zero:
                area_a = aw * ah
            for j in range(0, nb):
                bx1: f32 = boxes_b[j, 0]
                by1: f32 = boxes_b[j, 1]
                bx2: f32 = boxes_b[j, 2]
                by2: f32 = boxes_b[j, 3]
                ix1: f32 = ax1
                if bx1 > ix1:
                    ix1 = bx1
                iy1: f32 = ay1
                if by1 > iy1:
                    iy1 = by1
                ix2: f32 = ax2
                if bx2 < ix2:
                    ix2 = bx2
                iy2: f32 = ay2
                if by2 < iy2:
                    iy2 = by2
                iw: f32 = ix2 - ix1
                if iw < zero:
                    iw = zero
                ih: f32 = iy2 - iy1
                if ih < zero:
                    ih = zero
                inter: f32 = iw * ih
                union: f32 = area_a + area_b_buf[j] - inter
                if union > 0.0:
                    out_iou[i, j] = inter / union
                else:
                    out_iou[i, j] = zero
        return na

    return stdlib_box_iou_matrix_f32


def box_iou_matrix_f32(boxes_a: Any, boxes_b: Any, out: Optional[Any] = None) -> Any:
    """Pairwise xyxy IoU matrix `(N, M)` `float32` for `(N, 4)` and `(M, 4)` bounding boxes."""
    if np is None:
        raise ImportError("box_iou_matrix_f32 requires numpy")
    a = np.ascontiguousarray(boxes_a, dtype=np.float32)
    b = np.ascontiguousarray(boxes_b, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 4:
        raise ValueError(f"Expected boxes_a shape (N, 4), got {a.shape}")
    if b.ndim != 2 or b.shape[1] != 4:
        raise ValueError(f"Expected boxes_b shape (M, 4), got {b.shape}")
    na, nb = int(a.shape[0]), int(b.shape[0])
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.float32)
    if out is None:
        out_arr = np.empty((na, nb), dtype=np.float32)
    else:
        if not (isinstance(out, np.ndarray) and out.dtype == np.float32 and out.shape == (na, nb) and out.flags.c_contiguous and out.flags.writeable):
            raise ValueError(f"out must be writable C-contiguous float32 ({na}, {nb})")
        out_arr = out
    ws = getattr(_VISION_TLS, "iou_area_b", None)
    if ws is None or ws.shape[0] < nb:
        cap = max(nb, 256) if nb <= 16384 else nb
        ws_new = np.empty(cap, dtype=np.float32)
        if nb <= 16384:
            _VISION_TLS.iou_area_b = ws_new
        ws = ws_new
    area_b_buf = ws[:nb]
    get_box_iou_matrix_f32()(a, b, area_b_buf, out_arr)
    return out_arr


@lru_cache(maxsize=1)
def get_polygon_contains_points_f32() -> Any:
    """Verified parallel ray-casting point-in-polygon mask (`u8`) for `(N, 2)` points and `(V, 2)` polygon."""

    @verified
    def stdlib_polygon_contains_points_f32(
        points: Slice2D[f32],
        polygon: Slice2D[f32],
        out_mask: MutSlice[u8],
    ) -> i64:
        requires(rows(points) >= 1 and rows(points) <= 1048576)
        requires(cols(points) == 2)
        requires(rows(polygon) >= 3 and rows(polygon) <= 65536)
        requires(cols(polygon) == 2)
        requires(len(out_mask) == rows(points))
        requires(finite(points))
        requires(finite(polygon))
        n: i64 = rows(points)
        v: i64 = rows(polygon)
        min_x: f32 = polygon[0, 0]
        max_x: f32 = polygon[0, 0]
        min_y: f32 = polygon[0, 1]
        max_y: f32 = polygon[0, 1]
        for k in range(1, v):
            vx: f32 = polygon[k, 0]
            vy: f32 = polygon[k, 1]
            if vx < min_x:
                min_x = vx
            if vx > max_x:
                max_x = vx
            if vy < min_y:
                min_y = vy
            if vy > max_y:
                max_y = vy
        for i in prange(0, n):
            px: f32 = points[i, 0]
            py: f32 = points[i, 1]
            if px < min_x or px > max_x or py < min_y or py > max_y:
                out_mask[i] = u8(0)
                continue
            inside: i64 = 0
            j: i64 = v - 1
            for k in range(0, v):
                xk: f32 = polygon[k, 0]
                yk: f32 = polygon[k, 1]
                xj: f32 = polygon[j, 0]
                yj: f32 = polygon[j, 1]
                cond_a: i64 = 0
                if yk > py:
                    cond_a = 1
                cond_b: i64 = 0
                if yj > py:
                    cond_b = 1
                if cond_a != cond_b:
                    dy: f32 = yj - yk
                    if dy > 0.0:
                        x_int: f32 = (xj - xk) * (py - yk) / dy + xk
                        if px < x_int:
                            inside = 1 - inside
                    elif dy < 0.0:
                        x_int2: f32 = (xj - xk) * (py - yk) / dy + xk
                        if px < x_int2:
                            inside = 1 - inside
                j = k
            out_mask[i] = u8(inside)
        return n

    return stdlib_polygon_contains_points_f32


def polygon_contains_points_f32(points: Any, polygon: Any, out: Optional[Any] = None) -> Any:
    """Parallel ray-casting point-in-polygon mask `(N,)` `uint8` (`0` or `1`)."""
    if np is None:
        raise ImportError("polygon_contains_points_f32 requires numpy")
    pts = np.ascontiguousarray(points, dtype=np.float32)
    poly = np.ascontiguousarray(polygon, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected points shape (N, 2), got {pts.shape}")
    if poly.ndim != 2 or poly.shape[1] != 2 or poly.shape[0] < 3:
        raise ValueError(f"Expected polygon shape (V>=3, 2), got {poly.shape}")
    n = int(pts.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.uint8)
    if out is None:
        out_arr = np.empty(n, dtype=np.uint8)
    else:
        if not (isinstance(out, np.ndarray) and out.dtype == np.uint8 and out.shape == (n,) and out.flags.c_contiguous and out.flags.writeable):
            raise ValueError(f"out must be writable C-contiguous uint8 ({n},)")
        out_arr = out
    get_polygon_contains_points_f32()(pts, poly, out_arr)
    return out_arr


__all__ = [
    "get_video_f32_to_gbr_u8",
    "get_video_f32_mode_to_gbr_u8",
    "get_patchify_norm_u8",
    "get_lanczos3_resize_u8",
    "get_mrope_positions_3d_i32",
    "get_bicubic_resize_u8",
    "get_png_pack_stored_deflate_u8",
    "get_rgba_composite_bilinear_patchify_norm_u8",
    "get_qwen_vl_bicubic_merge_patchify_norm_u8",
    "get_qwen_vl_merge_patchify_norm_u8",
    "get_nv12_bilinear_patchify_norm_u8",
    "get_exif_lanczos_multicrop_norm_f32",
    "get_exif_lanczos_pass1_rows_f32",
    "get_exif_lanczos_pass2_rows_f32",
    "get_video_letterbox_grid_u8",
    "get_yolo_letterbox_bgr2rgb_chw_norm_f32",
    "get_random_hsv_bgr_u8",
    "get_nms_xyxy_f32",
    "get_rotated_nms_probiou_f32",
    "get_box_iou_matrix_f32",
    "get_polygon_contains_points_f32",
    "video_f32_to_gbr_u8",
    "patchify_norm_u8",
    "lanczos3_resize_u8",
    "mrope_positions_3d_i32",
    "bicubic_resize_u8",
    "encode_png_uncompressed_u8",
    "rgba_composite_bilinear_patchify_norm_u8",
    "qwen_vl_bicubic_merge_patchify_norm_u8",
    "nv12_bilinear_patchify_norm_u8",
    "exif_lanczos_multicrop_norm_f32",
    "video_letterbox_grid_u8",
    "yolo_letterbox_bgr2rgb_chw_norm_f32",
    "random_hsv_bgr_u8",
    "nms_xyxy_f32",
    "rotated_nms_probiou_f32",
    "box_iou_matrix_f32",
    "polygon_contains_points_f32",
]
