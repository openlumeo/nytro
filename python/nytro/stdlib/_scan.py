"""Restore padded PNG RGBA8 scanlines and optionally key an independent output."""
from nytro import MutSlice2D, cols, i64, requires, rows, u8, verified


@verified(backend="c")
def scan(
    data: MutSlice2D[u8],
    out: MutSlice2D[u8],
    width: i64,
    height: i64,
    r0: i64,
    r1: i64,
    g0: i64,
    g1: i64,
    b0: i64,
    b1: i64,
    cutoff: i64,
) -> tuple[i64, i64]:
    requires(1 <= width <= 65536)
    requires(1 <= height <= 65536)
    requires(rows(data) == height + 1)
    requires(rows(out) == height)
    requires(cols(out) == 4 * width)
    requires(cols(data) >= 5)
    requires(cols(data) == 4 * width + 1)
    requires(0 <= r0 <= r1)
    requires(r1 <= 255)
    requires(0 <= g0 <= g1)
    requires(g1 <= 255)
    requires(0 <= b0 <= b1)
    requires(b1 <= 255)
    requires(-1 <= cutoff <= 255)
    clear: i64 = 0
    partial: i64 = 0
    for y in range(height):
        mode: i64 = i64(data[y + 1, 0])
        if mode > 4:
            return -1, -1
        for j in range(1, cols(data)):
            a: i64 = 0
            b: i64 = i64(data[y, j])
            c: i64 = 0
            if j >= 5:
                a = i64(data[y + 1, j - 4])
                c = i64(data[y, j - 4])
            value: i64 = 0
            if mode == 1:
                value = a
            elif mode == 2:
                value = b
            elif mode == 3:
                value = (a + b) >> 1
            elif mode == 4:
                pa: i64 = abs(b - c)
                pb: i64 = abs(a - c)
                pc: i64 = abs(a + b - 2 * c)
                if pa <= pb and pa <= pc:
                    value = a
                elif pb <= pc:
                    value = b
                else:
                    value = c
            data[y + 1, j] = u8((i64(data[y + 1, j]) + value) & 255)
        for x in range(width):
            k: i64 = 1 + 4 * x
            t: i64 = 4 * x
            if k + 3 < cols(data) and t + 3 < cols(out):
                if cutoff >= 0 and (
                    data[y + 1, k + 3] <= cutoff
                    or (
                        r0 <= data[y + 1, k] <= r1
                        and g0 <= data[y + 1, k + 1] <= g1
                        and b0 <= data[y + 1, k + 2] <= b1
                    )
                ):
                    out[y, t] = 0
                    out[y, t + 1] = 0
                    out[y, t + 2] = 0
                    out[y, t + 3] = 0
                    clear += 1
                else:
                    out[y, t] = data[y + 1, k]
                    out[y, t + 1] = data[y + 1, k + 1]
                    out[y, t + 2] = data[y + 1, k + 2]
                    out[y, t + 3] = data[y + 1, k + 3]
                    if cutoff >= 0 and data[y + 1, k + 3] < 255:
                        partial += 1
    return clear, partial
