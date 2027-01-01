"""Nytro v0.10.0 Verified Multi-Core CPU Parallel ML Kernels (`prange`).

Every `prange(...)` loop below is mathematically proved data-race-free (zero WAW,
WAR, RAW, and outer-scalar races) by BOTH Tier-0 Flux AND the standalone
foundational `nytro-check` TCB (`RULE PAR_RACE_FREE <buf> AXIS <1d|row|col>`),
with Lean 4 thread-disjointness theorems exported automatically!
"""


@verified
def par_matmul_f64(a: Slice2D[f64], b: Slice2D[f64], c: MutSlice2D[f64]) -> i64:
    requires(rows(a) >= 1)
    requires(cols(a) >= 1)
    requires(cols(b) >= 1)
    requires(rows(a) <= 4096)
    requires(cols(a) <= 4096)
    requires(cols(b) <= 4096)
    requires(rows(b) == cols(a))
    requires(rows(c) == rows(a))
    requires(cols(c) == cols(b))
    ensures(result >= 1)

    m: i64 = rows(a)
    k: i64 = cols(a)
    n: i64 = cols(b)
    for i in prange(0, m):
        for j in range(0, n):
            c[i, j] = 0.0
        for p in range(0, k):
            aik: f64 = a[i, p]
            for j in range(0, n):
                c[i, j] += aik * b[p, j]
    return m * n


@verified
def par_matmul_f32(a: Slice2D[f32], b: Slice2D[f32], c: MutSlice2D[f32]) -> i64:
    requires(rows(a) >= 1)
    requires(cols(a) >= 1)
    requires(cols(b) >= 1)
    requires(rows(a) <= 4096)
    requires(cols(a) <= 4096)
    requires(cols(b) <= 4096)
    requires(rows(b) == cols(a))
    requires(rows(c) == rows(a))
    requires(cols(c) == cols(b))
    ensures(result >= 1)

    m: i64 = rows(a)
    k: i64 = cols(a)
    n: i64 = cols(b)
    for i in prange(0, m):
        for j in range(0, n):
            c[i, j] = f32(0.0)
        for p in range(0, k):
            aik: f32 = a[i, p]
            for j in range(0, n):
                c[i, j] += aik * b[p, j]
    return m * n


@verified
def par_row_softmax_f32(x: Slice2D[f32], out: MutSlice2D[f32]) -> i64:
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(rows(x) <= 4096)
    requires(cols(x) <= 4096)
    requires(rows(out) == rows(x))
    requires(cols(out) == cols(x))
    ensures(result >= 1)

    m: i64 = rows(x)
    n: i64 = cols(x)
    for r in prange(0, m):
        mx: f32 = x[r, 0]
        for c in range(1, n):
            v: f32 = x[r, c]
            if v > mx:
                mx = v
        denom: f32 = f32(0.0)
        for c in range(0, n):
            e: f32 = exp(x[r, c] - mx)
            out[r, c] = e
            denom += e
        if denom < f32(1.0):
            denom = f32(1.0)
        for c in range(0, n):
            out[r, c] = out[r, c] / denom
    return m


@verified
def par_transpose_f64(a: Slice2D[f64], out: MutSlice2D[f64]) -> i64:
    requires(rows(a) >= 1)
    requires(cols(a) >= 1)
    requires(rows(a) <= 4096)
    requires(cols(a) <= 4096)
    requires(rows(out) == cols(a))
    requires(cols(out) == rows(a))
    ensures(result >= 1)

    m: i64 = rows(a)
    n: i64 = cols(a)
    for i in prange(0, m):
        for j in range(0, n):
            out[j, i] = a[i, j]
    return m


@verified
def par_swiglu_f32(gate: Slice[f32], up: Slice[f32], out: MutSlice[f32]) -> i64:
    requires(len(gate) >= 1)
    requires(len(gate) <= 4000000)
    requires(len(up) == len(gate))
    requires(len(out) == len(gate))
    ensures(result >= 1)

    n: i64 = len(gate)
    for i in prange(0, n):
        g: f32 = gate[i]
        sig: f32 = f32(1.0) / (f32(1.0) + exp(-g))
        out[i] = g * sig * up[i]
    return n
