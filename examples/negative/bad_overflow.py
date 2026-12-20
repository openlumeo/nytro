@verified
def buggy_overflow(prices: Slice[i64], qtys: Slice[i64]) -> i64:
    requires(len(prices) >= 1)
    requires(len(prices) <= 1000000)
    requires(len(qtys) == len(prices))
    requires(all_in(prices, 0, 100000000000))
    requires(all_in(qtys, 0, 100000000000))
    # BUG: 10^11 * 10^11 = 10^22 > i64::MAX (9.22e18)!
    n: i64 = len(prices)
    total: i64 = 0
    for i in range(0, n):
        total += prices[i] * qtys[i]
    return total
