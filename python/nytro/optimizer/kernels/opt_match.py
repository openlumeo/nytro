from nytro import i64, requires, verified


@verified(backend="c")
def opt_match_kernel(x: i64, threshold: i64) -> i64:
    requires(x >= 0)
    requires(x <= 1000000000)
    requires(threshold >= 0)
    requires(threshold <= 1000000000)
    if x > threshold:
        return 1
    return 0
