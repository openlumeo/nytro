"""Vertical 2: Data Pipelines & Columnar Engines (Arrow/NumPy Null-Masked Scans).

Zero-copy columnar `values: Slice[f64]` + validity `mask: Slice[u8]` -> `out: MutSlice[f64]`.
0% bounds annotations; Tier-0 Flux infers all slice bounds from relational lengths.
"""


@verified
def masked_prefix_sum(values: Slice[f64], mask: Slice[u8], out: MutSlice[f64]) -> f64:
    requires(len(mask) == len(values))
    requires(len(out) == len(values))

    n: i64 = len(values)
    acc: f64 = 0.0
    for i in range(0, n):
        if mask[i] != 0:
            acc += values[i]
        out[i] = acc
    return acc


@verified
def masked_weighted_sum(values: Slice[f64], weights: Slice[f64], mask: Slice[u8]) -> f64:
    requires(len(weights) == len(values))
    requires(len(mask) == len(values))

    n: i64 = len(values)
    total: f64 = 0.0
    for i in range(0, n):
        if mask[i] != 0:
            total += values[i] * weights[i]
    return total
