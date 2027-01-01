"""Track 3 (`T3.2`): Exo-2-Style Verified 2D Matrix-Multiply (`C = A @ B`) via `BOUNDS_REL`.

Uses `shape_2d` contracts + cache-optimal `i-p-j` loop order so the innermost `j`-loop
streams contiguously over rows of `B` and `C` (emitting NEON/AVX FMA vector loops with
ZERO bounds checks!). Every `a[i*k + p]`, `b[p*n + j]`, `c[i*n + j]` access is formally
proved in-bounds via `RULE BOUNDS_REL` and exported to Lean 4.
"""


@verified
def matmul_ikj(a: Slice[f64], b: Slice[f64], c: MutSlice[f64], m: i64, k: i64, n: i64) -> f64:
    requires(m >= 1)
    requires(m <= 2048)
    requires(k >= 1)
    requires(k <= 2048)
    requires(n >= 1)
    requires(n <= 2048)
    requires(shape_2d(a, m, k))
    requires(shape_2d(b, k, n))
    requires(shape_2d(c, m, n))

    for i in range(0, m):
        for j in range(0, n):
            c[i * n + j] = 0.0
        for p in range(0, k):
            aik: f64 = a[i * k + p]
            for j in range(0, n):
                c[i * n + j] = c[i * n + j] + aik * b[p * n + j]
    return c[0]
