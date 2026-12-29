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
from typing import Any, Optional, Tuple as PyTuple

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
    dim0,
    dim1,
    dim2,
    ensures,
    f32,
    f64,
    finite,
    i32,
    i64,
    local_array,
    prange,
    requires,
    rows,
    sin,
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
                qr: i64 = i64(rf + 0.5)
                qg: i64 = i64(gf + 0.5)
                qb: i64 = i64(bf + 0.5)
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
                    sc: f64 = (w2 * inv_ww) * 4194304.0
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
                    scy: f64 = (wy2 * inv_ww_y) * 4194304.0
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


def video_f32_to_gbr_u8(frame_hwc: Any) -> Any:
    """Fused `prange` normalize `[-1, 1] -> [0, 1]` + clamp + quantize + GBR planar `(3, H, W)` `u8`."""
    if np is None:
        raise ImportError("video_f32_to_gbr_u8 requires numpy for 3D tensor inputs")
    src = np.ascontiguousarray(frame_hwc, dtype=np.float32)
    if src.ndim != 3 or src.shape[2] != 3:
        raise ValueError(f"video_f32_to_gbr_u8 expects shape (H, W, 3), got {src.shape}")
    h, w, _ = src.shape
    if h == 0 or w == 0:
        return np.empty((3, h, w), dtype=np.uint8)
    out = np.empty((3, h, w), dtype=np.uint8)
    get_video_f32_to_gbr_u8()(src, out)
    return out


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


__all__ = [
    "get_video_f32_to_gbr_u8",
    "get_patchify_norm_u8",
    "get_lanczos3_resize_u8",
    "get_mrope_positions_3d_i32",
    "get_bicubic_resize_u8",
    "get_png_pack_stored_deflate_u8",
    "video_f32_to_gbr_u8",
    "patchify_norm_u8",
    "lanczos3_resize_u8",
    "mrope_positions_3d_i32",
    "bicubic_resize_u8",
    "encode_png_uncompressed_u8",
]
