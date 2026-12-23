# Data, Apache Arrow, Polars & DuckDB Cookbook

[Nytro website](https://nytro.openlumeo.com/)

**Who this guide is for:** Data engineers, analytics engineers, and feature-store teams replacing slow Python UDFs (`50×–500×` overhead) across PyArrow, Polars, and DuckDB without spinning up a separate Rust/C++ repo.

**What Nytro solves for you:**
- Standard Python UDFs serialize row-by-row through the GIL and drop throughput by orders of magnitude.
- Writing custom C++/Rust UDF extensions introduces separate build pipelines and unproved pointer/offset math on nullable Arrow buffers.
- Nytro’s 1-decorator **`@verified_udf`** operates **zero-copy over the Apache Arrow C Data Interface (`__arrow_c_array__`)** with proved bounds over validity bitmaps, non-zero slice offsets, and UTF-8 string offsets — and enforces **No-Proof-No-UDF** before loading.

---

## Live-Measured Data & UDF Performance (Apple M3 Pro)

| Data / UDF Workload (100K Rows) | Pure Python UDF | Pandas `2.3.3` / NumPy (Unchecked) | Hand-Written `clang++ -O3` | **Nytro `v3.0.0` (`@verified_udf`)** | Mathematically Proved |
|---|---:|---:|---:|---:|---|
| **Nullable Factor Z-Score UDF** (`benchmarks/test_v30_arrow_udf.py`) | `29.87 ms` | `0.225 ms` (temp mask copies, no Arrow bitmap) | `0.178 ms` (manual C++ ext) | **`0.231 ms`** (**`129×` Python**, `~1.03×` NumPy, zero-copy Arrow) | `BOUNDS_INT`, `DIV_NONZERO`, `FP_FINITE`, null-bitmap & offset safety |
| **Chunked Non-Zero Offset Arrow Batches** (`ArrowChunkedColumn`) | Copies / loops | Copies on non-zero offsets | Custom C++/Rust | **Zero-copy offset-aware C11** | `BOUNDS_INT` across arbitrary slice offsets & chunks |
| **UTF-8 Arrow String Views (`mode="string"`)** | Row-by-row Python | Python string objects | Manual C++ | **Zero-copy `(offsets, data, valid)` C11** | `BOUNDS_INT` on `offsets[i]..offsets[i+1]` into byte slice |
| **UDF Compliance & Tamper Audit** | None | None | None | **Pre-`dlopen` `nytro-check` + `audit-report`** | Unverified or tampered UDF cannot load into Polars/DuckDB |

---

## 1. Zero-Proof Level-1 Data Stdlib (`nytro.stdlib.data`)

```python
import numpy as np
from nytro.stdlib import data

vals = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
valid = np.array([1, 0, 1, 1], dtype=np.uint8)
total, count = data.nullable_sum_count(vals, valid)
```

---

## 2. 1-Decorator Nullable `@verified_udf` (PyArrow, Polars, DuckDB, or Zero-Dep `ArrowColumn`)

```python
import numpy as np
from nytro import Slice, MutSlice, f64, i64, u8, requires, verified_udf
from nytro.arrow_udf import ArrowColumn, ArrowChunkedColumn, apply_chunked_udf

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

---

## 3. Polars & DuckDB 1-Line Registration

```python
from nytro.arrow_udf import polars_map_batches, register_duckdb_udf

# Polars expression:
# df.select(polars_map_batches(pl.col("price"), clip_and_scale, return_dtype=pl.Float64))

# DuckDB vectorized Arrow SQL UDF:
# register_duckdb_udf(con, "verified_scale", clip_and_scale, return_type="DOUBLE")
# con.sql("SELECT verified_scale(price) FROM trades")
```

---

## 4. Zero-Copy Arrow UTF-8 String Views (`mode="string"`)

```python
from nytro import Slice, MutSlice, i32, i64, u8, verified_udf

@verified_udf(mode="string")
def ascii_upper(
    offsets: Slice[i32], data: Slice[u8], valid: Slice[u8],
    out_lens: MutSlice[i32], out_bytes: MutSlice[u8],
) -> i64:
    ...
```

Null masks (`valid`) and UTF-8 byte offsets are preserved end-to-end with **No-Proof-No-UDF** enforced via `nytro-check`. Run `python3 benchmarks/test_v30_arrow_udf.py` to reproduce all Arrow/Polars/DuckDB UDF tests locally.
