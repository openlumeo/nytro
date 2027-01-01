"""Vertical 1: ML Kernels & AI Infra (Fused RMSNorm + Stabilized Softmax).

Zero-copy NumPy/DLPack views, 0% manual bounds annotations, proved non-zero
denominators (`sqrt(mean_sq + eps) > 0` and `sum_exp > 0`), Higham-certified
4-lane SIMD tree reduction (`fp_reassoc_tol(1e-10)`), bounds-elided LLVM SIMD.
"""


@verified
def rmsnorm(x: Slice[f64], weight: Slice[f64], out: MutSlice[f64], eps: f64) -> f64:
    requires(len(x) >= 1)
    requires(len(x) <= 1000000)
    requires(len(weight) == len(x))
    requires(len(out) == len(x))
    requires(all_in(x, -1e150, 1e150))
    requires(eps > 0.0)
    requires(eps <= 1e300)
    requires(fp_reassoc_tol(1e-10))
    ensures(result > 0.0)

    n: i64 = len(x)
    sum_sq: f64 = 0.0
    for i in range(0, n):
        v: f64 = x[i]
        sum_sq += v * v

    mean_sq: f64 = sum_sq / f64(n)
    inv_rms: f64 = 1.0 / sqrt(mean_sq + eps)
    for i in range(0, n):
        out[i] = x[i] * inv_rms * weight[i]
    return inv_rms


@verified
def softmax(x: Slice[f64], out: MutSlice[f64]) -> f64:
    requires(len(x) >= 1)
    requires(len(x) <= 1000000)
    requires(len(out) == len(x))
    requires(finite(x))
    ensures(result > 0.0)

    n: i64 = len(x)
    max_v: f64 = x[0]
    for i in range(1, n):
        if x[i] > max_v:
            max_v = x[i]

    sum_exp: f64 = 0.0
    for i in range(0, n):
        e: f64 = exp(x[i] - max_v)
        out[i] = e
        sum_exp += e

    if sum_exp < 1.0:
        sum_exp = 1.0
    inv_sum: f64 = 1.0 / sum_exp
    for i in range(0, n):
        out[i] = out[i] * inv_sum
    return sum_exp
