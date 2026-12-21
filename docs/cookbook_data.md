# Data, Apache Arrow, Polars & DuckDB Cookbook

Replace slow row-by-row Python UDFs (`50×`–`500×` overhead) with 1-decorator, zero-copy, formally verified native kernels over the **Apache Arrow C Data Interface** (`__arrow_c_array__`).

## 1. Nullable Column `@verified_udf` (`57.5×` Faster Than Python)

```python
import numpy as np
from pyrattle import Slice, MutSlice, f64, i64, u8, requires, verified_udf
from pyrattle.arrow_udf import ArrowColumn, ArrowChunkedColumn, apply_chunked_udf

@verified_udf(mode="map", out_dtype=np.float64)
def clip_and_scale(vals: Slice[f64], valid: Slice[u8], out: MutSlice[f64], k: f64) -> i64:
    requires(len(vals) >= 1 and len(vals) <= 10000000)
    requires(len(valid) == len(vals))
    requires(len(out) == len(vals))
    cnt: i64 = 0
    for i in range(0, len(vals)):
        if valid[i] != u8(0):
            out[i] = vals[i] * k
            cnt += 1
        else:
            out[i] = 0.0
    return cnt

# Works natively with PyArrow Array, Polars Series, DuckDB, OR zero-dep ArrowColumn:
col = ArrowColumn(np.array([1.0, 2.0, 3.0, 4.0]), valid=np.array([1, 0, 1, 1], dtype=np.uint8))
sliced = col.slice(1, 3)  # Zero-copy non-zero Arrow offset!
out = clip_and_scale(sliced, 10.0)

# Multi-batch ChunkedArray / ArrowChunkedColumn:
chunked_out = apply_chunked_udf(clip_and_scale, ArrowChunkedColumn([col.slice(0, 2), col.slice(2, 2)]), 10.0)
```

## 2. Polars & DuckDB 1-Line Registration

```python
from pyrattle.arrow_udf import polars_map_batches, register_duckdb_udf

# Polars expression:
# df.select(polars_map_batches(pl.col("price"), clip_and_scale, return_dtype=pl.Float64))

# DuckDB vectorized Arrow SQL UDF:
# register_duckdb_udf(con, "verified_scale", clip_and_scale, return_type="DOUBLE")
# con.sql("SELECT verified_scale(price) FROM trades")
```

## 3. Zero-Copy Arrow UTF-8 String Views (`mode="string"`)

```python
@verified_udf(mode="string")
def ascii_upper(
    offsets: Slice[i32], data: Slice[u8], valid: Slice[u8],
    out_lens: MutSlice[i32], out_bytes: MutSlice[u8],
) -> i64:
    ...
```

Null masks (`valid`) and UTF-8 byte offsets are preserved end-to-end with **No-Proof-No-UDF** enforced via `pyrattle-check`.
