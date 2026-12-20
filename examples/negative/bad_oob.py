@verified
def buggy_oob(a: Slice[f64]) -> f64:
    requires(len(a) >= 1)
    n: i64 = len(a)
    acc: f64 = 0.0
    for i in range(0, n):
        # BUG: off-by-one `a[i + 1]` accesses index `n` on last iteration!
        acc += a[i + 1]
    return acc
