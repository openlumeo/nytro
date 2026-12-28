"""Verified, CPU-only byte transforms. Kernel compilation is lazy.

Use a private, contiguous byte buffer for each mutable argument. Do not mutate
inputs through another reference while a call runs. Kernels automatically lower
through Nytro's interval-proved narrow-width SIMD pass across x86-64, ARM64,
and MSVC with zero opt-in flags.
"""
from __future__ import annotations

from operator import index


def _bytes(view, *, writable=False):
    data = memoryview(view)
    if data.ndim != 1 or not data.c_contiguous or data.format != "B":
        raise TypeError("expected a contiguous one-dimensional unsigned byte buffer")
    if writable and data.readonly:
        raise TypeError("destination must be writable")
    return data


def _channel(v):
    v = index(v)
    if not 0 <= v <= 255:
        raise ValueError("channel must be in [0,255]")
    return v


def _pixels(buf):
    if len(buf) % 4 or len(buf) > 400_000_000:
        raise ValueError("expected at most 100 million whole RGBA pixels")
    return len(buf) // 4


def rgba_box_inplace(pixels, lower, upper, *, alpha_cutoff=8):
    """Clear RGBA pixels inside an inclusive RGB box or with alpha <= cutoff.

    Return the final transparent and partially transparent counts.
    """
    p = _bytes(pixels, writable=True)
    n = _pixels(p)
    lo, hi = tuple(map(_channel, lower)), tuple(map(_channel, upper))
    cutoff = _channel(alpha_cutoff)
    if len(lo) != 3 or len(hi) != 3 or any(a > b for a, b in zip(lo, hi)):
        raise ValueError("expected ordered RGB triples")
    from ._rgba_kernel import rgba_box

    return rgba_box(p, n, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], cutoff)


def sensor_difference_into(left, right, mask, threshold):
    """Write 255 where absolute difference exceeds threshold, else zero.

    Return event count and sum of all absolute differences.
    """
    a, b, out = _bytes(left), _bytes(right), _bytes(mask, writable=True)
    if not (len(a) == len(b) == len(out) <= 100_000_000):
        raise ValueError("buffers must have the same length up to 100 million bytes")
    threshold = _channel(threshold)
    from ._byte_kernels import sensor_difference_mask

    return sensor_difference_mask(a, b, out, len(a), threshold)


def rgba_luma_into(pixels, luma, threshold):
    """Write (77R + 150G + 29B + 128) >> 8 and count bright and transparent pixels.

    A bright pixel has luma >= threshold. This fixed-point rule is explicitly
    defined here and can differ by one from other luminance conversions.
    """
    p, out = _bytes(pixels), _bytes(luma, writable=True)
    n = _pixels(p)
    if n != len(out):
        raise ValueError("expected one output byte per pixel")
    threshold = _channel(threshold)
    from ._byte_kernels import rgba_luma_mask

    return rgba_luma_mask(p, out, n, threshold)


def _key_ranges(key, tolerance):
    color = tuple(map(_channel, key))
    if len(color) != 3:
        raise ValueError("expected an RGB triple")
    t = _channel(tolerance)
    return tuple(x for c in color for x in (max(0, c - t), min(255, c + t)))


def rgba_key_into(source, destination, key, tolerance, *, alpha_cutoff=8):
    """Read straight RGBA8 without changing it. Write a separate keyed image."""
    src = _bytes(source)
    dst = _bytes(destination, writable=True)
    n = _pixels(src)
    if len(dst) != len(src):
        raise ValueError("expected equally sized, disjoint RGBA8 buffers")
    bounds = _key_ranges(key, tolerance)
    from ._copy_box import copy_box

    return copy_box(src, dst, n, *bounds, _channel(alpha_cutoff))


class RGBA8Scanlines:
    """One reusable workspace for a single synchronous caller.

    Fill filtered with exactly height PNG scanlines, each containing a filter
    byte followed by 4*width residual bytes. Never include the PNG container.
    Each restore destroys those residuals. Refill before the next call.
    Output is borrowed until the next call. Discard output after any error.
    """

    def __init__(self, width, height):
        width, height = index(width), index(height)
        if not (1 <= width <= 65536 and 1 <= height <= 65536 and width * height <= 16_000_000):
            raise ValueError("invalid RGBA8 geometry")
        self._size = width, height
        stride = 4 * width + 1
        raw = memoryview(bytearray(stride * (height + 1)))
        self._data = raw.cast("B", shape=(height + 1, stride))
        self._filtered = raw[stride:]
        self._out = bytearray(4 * width * height)
        self._target = memoryview(self._out).cast("B", shape=(height, 4 * width))

    @property
    def filtered(self):
        """Writable one-dimensional view for direct inflation by the caller."""
        return self._filtered[:]

    def restore(self, key=None, tolerance=0, *, alpha_cutoff=8):
        """Return (borrowed bytearray, counts). With no key, counts is None."""
        from ._scan import scan

        if key is None:
            bounds = (0, 0, 0, 0, 0, 0)
            cutoff = -1
        else:
            bounds = _key_ranges(key, tolerance)
            cutoff = _channel(alpha_cutoff)
        counts = scan(self._data, self._target, *self._size, *bounds, cutoff)
        if counts[0] < 0:
            raise ValueError("unknown PNG filter")
        return self._out, counts if key is not None else None
