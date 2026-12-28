from nytro import MutSlice, Slice, i64, requires, u8, verified


@verified(backend="c")
def copy_box(
    p: Slice[u8],
    out: MutSlice[u8],
    n: i64,
    r0: i64,
    r1: i64,
    g0: i64,
    g1: i64,
    b0: i64,
    b1: i64,
    cutoff: i64,
) -> tuple[i64, i64]:
    requires(0 <= n <= 100000000)
    requires(len(out) == 4 * n)
    requires(len(p) == 4 * n)
    requires(0 <= r0 <= r1)
    requires(r1 <= 255)
    requires(0 <= g0 <= g1)
    requires(g1 <= 255)
    requires(0 <= b0 <= b1)
    requires(b1 <= 255)
    requires(0 <= cutoff <= 255)
    clear: i64 = 0
    partial: i64 = 0
    for i in range(n):
        j: i64 = 4 * i
        if p[j + 3] <= cutoff or (
            r0 <= p[j] <= r1 and g0 <= p[j + 1] <= g1 and b0 <= p[j + 2] <= b1
        ):
            out[j] = 0
            out[j + 1] = 0
            out[j + 2] = 0
            out[j + 3] = 0
            clear += 1
        else:
            out[j] = p[j]
            out[j + 1] = p[j + 1]
            out[j + 2] = p[j + 2]
            out[j + 3] = p[j + 3]
            if p[j + 3] < 255:
                partial += 1
    return clear, partial
