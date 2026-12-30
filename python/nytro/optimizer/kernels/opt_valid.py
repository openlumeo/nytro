from nytro import i64, requires, verified


@verified(backend="c")
def opt_valid_kernel(x: i64, limit: i64) -> i64:
    requires(x >= -1000000000)
    requires(x <= 1000000000)
    requires(limit >= 0)
    requires(limit <= 1000000000)
    if x >= 0 and x <= limit:
        return 1
    return 0
