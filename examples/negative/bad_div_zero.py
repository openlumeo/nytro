@verified
def buggy_div_zero(x: Slice[f64], out: MutSlice[f64], eps: f64) -> f64:
    requires(len(x) >= 1)
    requires(len(out) == len(x))
    # BUG: forgot `requires(eps > 0.0)`, so `mean_sq + eps` can be 0.0!
    n: i64 = len(x)
    sum_sq: f64 = 0.0
    for i in range(0, n):
        v: f64 = x[i]
        sum_sq += v * v
    inv_rms: f64 = 1.0 / sqrt(sum_sq / f64(n) + eps)
    return inv_rms
