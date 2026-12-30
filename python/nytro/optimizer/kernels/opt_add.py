from nytro import i64, requires, verified


@verified(backend="c")
def opt_add_kernel(s: i64, x: i64) -> i64:
    requires(s >= 0)
    requires(s <= 4000000000000000000)
    requires(x >= 0)
    requires(x <= 1000000000)
    return s + x
