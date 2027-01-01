"""Everyday Python Expressiveness Showcase (`v0.6.0`):
- Native `f32` & `i32` zero-copy slices (`Slice[f32]`, `MutSlice[f32]`, `Slice[i32]`, `MutSlice[i32]`)
- Verified intra-module helper functions (`silu_f32`, `clamp_f32`, `tier_fee_bps`)
- `if` / `elif` / `else`, `continue`, `pass`, chained comparisons (`0 <= base_bps <= 500`)
- Multi-line parenthesized & backslash-continued expressions, index aug-assign (`accum[i] += ...`)
- Mixed-precision `f32` I/O + Higham-certified `f64` 4-lane SIMD reduction (`rmsnorm_f32`)
"""


@verified
def silu_f32(x: f32) -> f32:
    return x / (f32(1.0) + exp(-x))


@verified
def clamp_f32(x: f32, lo: f32, hi: f32) -> f32:
    if x < lo:
        return lo
    elif x > hi:
        return hi
    else:
        return x


@verified
def swiglu_clamped_f32(
    gate: Slice[f32],
    up: Slice[f32],
    out: MutSlice[f32],
    limit: f32,
) -> i64:
    requires(len(gate) >= 1)
    requires(len(gate) <= 1000000)
    requires(len(up) == len(gate))
    requires(len(out) == len(gate))
    requires(limit > 0.0)
    ensures(result >= 1)

    n: i64 = len(gate)
    for i in range(0, n):
        prod: f32 = (
            silu_f32(gate[i])
            * up[i]
        )
        out[i] = clamp_f32(prod, -limit, +limit)
    return n


@verified
def rmsnorm_f32(
    x: Slice[f32],
    weight: Slice[f32],
    out: MutSlice[f32],
    eps: f32,
) -> f32:
    requires(len(x) >= 1)
    requires(len(x) <= 1000000)
    requires(len(weight) == len(x))
    requires(len(out) == len(x))
    requires(finite(x))
    requires(finite(eps))
    requires(eps > 0.0)
    requires(fp_reassoc_tol(1e-10))
    ensures(result > 0.0)

    n: i64 = len(x)
    # Mixed-precision ML standard: accumulate f32 inputs in f64 (Higham 4-lane SIMD certified!)
    sum_sq: f64 = 0.0
    for i in range(0, n):
        v: f64 = f64(x[i])
        sum_sq += v * v

    inv_rms: f32 = f32(1.0 / sqrt(sum_sq / f64(n) + f64(eps)))
    for i in range(0, n):
        out[i] = x[i] * inv_rms * weight[i]
    return inv_rms


@verified
def tier_fee_bps(notional: i64) -> i64:
    if notional >= 1000000:
        return 2
    elif notional >= 100000:
        return 5
    else:
        return 10


@verified
def book_mark_i32(
    px: Slice[i32],
    qty: Slice[i32],
    accum: MutSlice[i32],
    base_bps: i32,
) -> i64:
    requires(len(px) >= 1)
    requires(len(px) <= 100000)
    requires(len(qty) == len(px))
    requires(len(accum) == len(px))
    requires(all_in(px, 0, 100000))
    requires(all_in(qty, 0, 1000))
    requires(all_in(accum, 0, 1000000))
    requires(0 <= base_bps <= 500)
    ensures(result >= 0)

    n: i64 = len(px)
    total_fee: i64 = 0
    for i in range(0, n):
        q: i64 = i64(qty[i])
        if q == 0:
            pass
            continue
        notional: i64 = i64(px[i]) * q
        bps: i64 = i64(base_bps) \
            + tier_fee_bps(notional)
        fee: i64 = (notional * bps) // 10000
        accum[i] += i32(fee)
        total_fee += fee
    return total_fee
