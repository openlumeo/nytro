@verified
def buggy_gpu_race(x: Slice[f64], out: MutSlice[f64]) -> i64:
    requires(len(x) >= 2)
    requires(len(out) == len(x))
    requires(gpu_grid(len(x)))

    n: i64 = len(x)
    for tid in range(0, n):
        # BUG: All GPU threads race writing to `out[0]`! (WAW data race)
        out[0] = x[tid]
    return n
