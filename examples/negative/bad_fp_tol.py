@verified
def buggy_impossible_fp_tol(x: Slice[f64]) -> f64:
    requires(len(x) >= 1)
    requires(len(x) <= 1000000)
    # BUG: Higham gamma_250002 ~= 2.78e-11 >> 1e-16! Impossible to prove!
    requires(fp_reassoc_tol(1e-16))
    n: i64 = len(x)
    s: f64 = 0.0
    for i in range(0, n):
        v: f64 = x[i]
        s += v * v
    return s
