"""Fused, verified byte transforms for sensor streams and RGBA images."""

from __future__ import annotations

from nytro import MutSlice, Slice, Tuple, i64, requires, u8, verified


@verified(backend="c")
def sensor_difference_mask(
    left: Slice[u8],
    right: Slice[u8],
    mask: MutSlice[u8],
    n: i64,
    threshold: i64,
) -> Tuple[i64, i64]:
    """Write a 0/255 excursion mask and return excursion count and total delta."""
    requires(0 <= n <= 100000000)
    requires(len(left) == n)
    requires(len(right) == n)
    requires(len(mask) == n)
    requires(0 <= threshold <= 255)
    count: i64 = 0
    total_delta: i64 = 0
    for i in range(n):
        a: i64 = i64(left[i])
        b: i64 = i64(right[i])
        delta: i64 = a - b
        if delta < 0:
            delta = 0 - delta
        total_delta += delta
        if delta > threshold:
            mask[i] = u8(255)
            count += 1
        else:
            mask[i] = u8(0)
    return count, total_delta


@verified(backend="c")
def rgba_luma_mask(
    rgba: Slice[u8],
    luma: MutSlice[u8],
    pixels: i64,
    threshold: i64,
) -> Tuple[i64, i64]:
    """Convert RGBA to 8-bit luma and return bright-pixel and zero-alpha counts."""
    requires(0 <= pixels <= 100000000)
    requires(len(rgba) == 4 * pixels)
    requires(len(luma) == pixels)
    requires(0 <= threshold <= 255)
    bright: i64 = 0
    transparent: i64 = 0
    for i in range(pixels):
        base: i64 = 4 * i
        red: i64 = i64(rgba[base])
        green: i64 = i64(rgba[base + 1])
        blue: i64 = i64(rgba[base + 2])
        alpha: i64 = i64(rgba[base + 3])
        value: i64 = (77 * red + 150 * green + 29 * blue + 128) >> 8
        luma[i] = u8(value)
        if value >= threshold:
            bright += 1
        if alpha == 0:
            transparent += 1
    return bright, transparent
