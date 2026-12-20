@verified
def buggy_immutable_write(x: Slice[f64]) -> f64:
    requires(len(x) >= 1)
    # BUG: mutating read-only Slice[f64]!
    x[0] = 42.0
    return x[0]
