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
from typing import Any, Optional, Tuple as PyTuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    LocalArray,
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


__all__ = [
    "get_video_f32_to_gbr_u8",
    "get_patchify_norm_u8",
    "get_lanczos3_resize_u8",
    "get_mrope_positions_3d_i32",
    "video_f32_to_gbr_u8",
    "patchify_norm_u8",
    "lanczos3_resize_u8",
    "mrope_positions_3d_i32",
]
