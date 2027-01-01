"""Priority #4 Showcase (`v0.7.0`): Native 2D Tensors (`Slice2D`/`MutSlice2D`) +
Bit-Exact L1/Register-Tiled GEMM Auto-Scheduling + User-Written Tiled Loops!

Zero `.ravel()`, zero manual `(m, k, n)` args, zero bounds checks, 100% proved via `BOUNDS_2D`
and independently witness-bound by `nytro-checker`:
1. `matmul_2d_f64`: Auto-scheduled into bit-exact L1 (`32x64x64`) + 4-row register-blocked GEMM!
2. `matmul_2d_f32`: Auto-scheduled into bit-exact `f32` L1 + 4-row NEON FMA GEMM!
3. `transpose_tiled_f64`: User-written cache-tiled `range(0, m, 32)` + `min(ii + 32, m)` 2D transpose!
4. `row_softmax_2d_f32`: Native 2D batch row-wise Softmax (`Slice2D[f32]` -> `MutSlice2D[f32]`)!
"""


@verified
def matmul_2d_f64(a: Slice2D[f64], b: Slice2D[f64], c: MutSlice2D[f64]) -> f64:
    requires(rows(a) >= 1)
    requires(rows(a) <= 2048)
    requires(cols(a) >= 1)
    requires(cols(a) <= 2048)
    requires(cols(b) >= 1)
    requires(cols(b) <= 2048)
    requires(rows(b) == cols(a))
    requires(rows(c) == rows(a))
    requires(cols(c) == cols(b))

    m: i64 = rows(a)
    k: i64 = cols(a)
    n: i64 = cols(b)
    for i in range(0, m):
        for j in range(0, n):
            c[i, j] = 0.0
        for p in range(0, k):
            aik: f64 = a[i, p]
            for j in range(0, n):
                c[i, j] += aik * b[p, j]
    return c[0, 0]


@verified
def matmul_2d_f32(a: Slice2D[f32], b: Slice2D[f32], c: MutSlice2D[f32]) -> f32:
    requires(rows(a) >= 1)
    requires(rows(a) <= 2048)
    requires(cols(a) >= 1)
    requires(cols(a) <= 2048)
    requires(cols(b) >= 1)
    requires(cols(b) <= 2048)
    requires(rows(b) == cols(a))
    requires(rows(c) == rows(a))
    requires(cols(c) == cols(b))

    m: i64 = rows(a)
    k: i64 = cols(a)
    n: i64 = cols(b)
    for i in range(0, m):
        for j in range(0, n):
            c[i, j] = f32(0.0)
        for p in range(0, k):
            aik: f32 = a[i, p]
            for j in range(0, n):
                c[i, j] += aik * b[p, j]
    return c[0, 0]


@verified
def transpose_tiled_f64(src: Slice2D[f64], dst: MutSlice2D[f64]) -> i64:
    requires(rows(src) >= 1)
    requires(rows(src) <= 4096)
    requires(cols(src) >= 1)
    requires(cols(src) <= 4096)
    requires(rows(dst) == cols(src))
    requires(cols(dst) == rows(src))
    ensures(result >= 1)

    m: i64 = rows(src)
    n: i64 = cols(src)
    for ii in range(0, m, 32):
        for jj in range(0, n, 32):
            for i in range(ii, min(ii + 32, m)):
                for j in range(jj, min(jj + 32, n)):
                    dst[j, i] = src[i, j]
    return m


@verified
def row_softmax_2d_f32(x: Slice2D[f32], out: MutSlice2D[f32]) -> f32:
    requires(rows(x) >= 1)
    requires(rows(x) <= 4096)
    requires(cols(x) >= 1)
    requires(cols(x) <= 4096)
    requires(rows(out) == rows(x))
    requires(cols(out) == cols(x))
    requires(finite(x))
    ensures(result > 0.0)

    b: i64 = rows(x)
    d: i64 = cols(x)
    last_sum: f32 = f32(1.0)
    for r in range(0, b):
        max_v: f32 = x[r, 0]
        for c in range(1, d):
            if x[r, c] > max_v:
                max_v = x[r, c]
        sum_e: f32 = f32(0.0)
        for c in range(0, d):
            e: f32 = exp(x[r, c] - max_v)
            out[r, c] = e
            sum_e += e
        if sum_e < f32(1.0):
            sum_e = f32(1.0)
        inv_s: f32 = f32(1.0) / sum_e
        for c in range(0, d):
            out[r, c] = out[r, c] * inv_s
        last_sum = sum_e
    return last_sum
