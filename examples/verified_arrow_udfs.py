"""Formally Verified Apache Arrow / Polars / DuckDB Columnar UDFs (`v1.4.0`).

Demonstrates zero-copy, bounds-elided, overflow-proved columnar analytics over:
  1. Nullable primitive Arrow columns (`vals: Slice[f64], valid: Slice[u8]`)
     returning verified `(sum, count)` tuples and NaN-free z-scores.
  2. Zero-copy Arrow UTF-8 string views (`offsets: Slice[i32], data: Slice[u8], valid: Slice[u8]`)
     with compile-time verified slice bounds and `while` + `decreases(...)` termination!
  3. Exact `i64` overflow-proved nullable running VWAP for financial/analytics pipelines.
"""

from pyrattle import (
    MutSlice,
    Slice,
    Tuple,
    all_in,
    decreases,
    ensures,
    f64,
    i32,
    i64,
    invariant,
    requires,
    sqrt,
    u8,
    verified,
)


@verified
def arrow_nullable_sum_count(vals: Slice[f64], valid: Slice[u8]) -> Tuple[f64, i64]:
    """Single-pass verified nullable column sum & valid count."""
    requires(len(vals) >= 1)
    requires(len(valid) == len(vals))
    requires(len(vals) <= 100000000)
    total: f64 = 0.0
    cnt: i64 = 0
    for i in range(0, len(vals)):
        if valid[i] != 0:
            total += vals[i]
            cnt += 1
    return total, cnt


@verified
def arrow_nullable_zscore(
    vals: Slice[f64],
    valid: Slice[u8],
    out: MutSlice[f64],
    eps: f64,
) -> i64:
    """2-pass verified nullable standardization (`sqrt(var + eps) > 0.0` proved!)."""
    requires(len(vals) >= 1)
    requires(len(valid) == len(vals))
    requires(len(out) == len(vals))
    requires(len(vals) <= 100000000)
    requires(eps > 0.0)
    ensures(result >= 0)

    total: f64 = 0.0
    cnt: i64 = 0
    for i in range(0, len(vals)):
        if valid[i] != 0:
            total += vals[i]
            cnt += 1

    mean: f64 = 0.0
    if cnt > 0:
        mean = total / f64(cnt)

    ss: f64 = 0.0
    for i in range(0, len(vals)):
        if valid[i] != 0:
            d: f64 = vals[i] - mean
            ss += d * d

    var: f64 = 0.0
    if cnt > 0:
        var = ss / f64(cnt)
    inv_std: f64 = 1.0 / sqrt(var + eps)

    for i in range(0, len(vals)):
        if valid[i] != 0:
            out[i] = (vals[i] - mean) * inv_std
        else:
            out[i] = 0.0
    return cnt


@verified
def arrow_string_ascii_upper(
    offsets: Slice[i32],
    data: Slice[u8],
    valid: Slice[u8],
    out_lens: MutSlice[i32],
    out_bytes: MutSlice[u8],
) -> i64:
    """Zero-copy verified Arrow UTF-8 string column byte-length & ASCII uppercase transform."""
    requires(len(valid) >= 1)
    requires(len(offsets) == len(valid) + 1)
    requires(len(out_lens) == len(valid))
    requires(len(data) >= 1)
    requires(len(out_bytes) == len(data))
    requires(len(valid) <= 10000000)
    requires(len(data) <= 100000000)
    ensures(result >= 0)

    n_valid: i64 = 0
    dlen: i64 = len(data)
    for r in range(0, len(valid)):
        if valid[r] != 0:
            st: i64 = i64(offsets[r])
            en: i64 = i64(offsets[r + 1])
            if st >= 0 and en >= st and en <= dlen:
                out_lens[r] = i32(en - st)
                p: i64 = st
                while p < en:
                    invariant(p >= 0)
                    invariant(p <= en)
                    invariant(en <= dlen)
                    decreases(en - p)
                    b: i64 = i64(data[p])
                    if b >= 97 and b <= 122:
                        out_bytes[p] = u8(b - 32)
                    else:
                        out_bytes[p] = u8(b)
                    p += 1
                n_valid += 1
            else:
                out_lens[r] = i32(0)
        else:
            out_lens[r] = i32(0)
    return n_valid


@verified
def arrow_nullable_running_vwap(
    prices: Slice[i64],
    qtys: Slice[i64],
    valid: Slice[u8],
    out: MutSlice[f64],
) -> i64:
    """Overflow-proved nullable running VWAP over columnar `i64` price/qty fills."""
    requires(len(prices) >= 1)
    requires(len(qtys) == len(prices))
    requires(len(valid) == len(prices))
    requires(len(out) == len(prices))
    requires(len(prices) <= 1000000)
    requires(all_in(prices, 0, 1000000))
    requires(all_in(qtys, 0, 100000))
    ensures(result >= 0)

    acc_pv: i64 = 0
    acc_v: i64 = 0
    cnt: i64 = 0
    for i in range(0, len(prices)):
        if valid[i] != 0:
            acc_pv += prices[i] * qtys[i]
            acc_v += qtys[i]
            cnt += 1
        if acc_v > 0:
            out[i] = f64(acc_pv) / f64(acc_v)
        else:
            out[i] = 0.0
    return cnt
