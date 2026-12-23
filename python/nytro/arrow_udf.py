"""Zero-Copy Apache Arrow / Polars / DuckDB Verified UDF Seam (`nytro.arrow_udf`).

Bridges Nytro `@verified` native kernels directly to the Python data stack via the
standard **Apache Arrow C Data Interface** (`__arrow_c_array__`):
  - **Zero-dependency:** Works with pure stdlib + NumPy, and interoperates natively with
    PyArrow (`pa.Array`), Polars (`pl.Series`), DuckDB (`con.create_function`), and
    Pandas Arrow-backed Series with zero extra glue.
  - **Nullable Column Support (`null_count >= 0`):** Reads Arrow's LSB-first validity
    bitmap (`buffers[0]`) honoring non-zero array `offset` cleanly.
  - **Zero-Copy Arrow UTF-8 / Binary Views (`u` / `z`):** Exposes `(offsets: Slice[i32],
    data: Slice[u8], valid: Slice[u8])` directly to verified string/bytes kernels.
  - **No-Proof-No-UDF:** Refuses to wrap any kernel whose `.pyrcert` fails independent
    `nytro-check` (`witnesses_bound=true`).
"""

from __future__ import annotations

import ctypes
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]

import nytro


class _ArrowSchema(ctypes.Structure):
    _fields_ = [
        ("format", ctypes.c_char_p),
        ("name", ctypes.c_char_p),
        ("metadata", ctypes.c_char_p),
        ("flags", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("children", ctypes.c_void_p),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


class _ArrowArray(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_int64),
        ("null_count", ctypes.c_int64),
        ("offset", ctypes.c_int64),
        ("n_buffers", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("buffers", ctypes.POINTER(ctypes.c_void_p)),
        ("children", ctypes.c_void_p),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


_SCHEMA_RELEASE_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowSchema))
_ARRAY_RELEASE_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_ArrowArray))


def _release_arrow_schema(ptr: Any) -> None:
    if ptr:
        ptr.contents.release = 0


def _release_arrow_array(ptr: Any) -> None:
    if ptr:
        ptr.contents.release = 0


_RELEASE_SCHEMA_CB = _SCHEMA_RELEASE_FN(_release_arrow_schema)
_RELEASE_ARRAY_CB = _ARRAY_RELEASE_FN(_release_arrow_array)
_RELEASE_SCHEMA_PTR = ctypes.cast(_RELEASE_SCHEMA_CB, ctypes.c_void_p)
_RELEASE_ARRAY_PTR = ctypes.cast(_RELEASE_ARRAY_CB, ctypes.c_void_p)


_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.restype = ctypes.c_void_p
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]

_PyCapsule_IsValid = ctypes.pythonapi.PyCapsule_IsValid
_PyCapsule_IsValid.restype = ctypes.c_int
_PyCapsule_IsValid.argtypes = [ctypes.py_object, ctypes.c_char_p]

if np is not None:
    _ARROW_FMT_TO_DTYPE: Dict[bytes, Any] = {
        b"g": np.dtype("float64"),
        b"f": np.dtype("float32"),
        b"e": np.dtype("float16"),
        b"l": np.dtype("int64"),
        b"i": np.dtype("int32"),
        b"C": np.dtype("uint8"),
        b"c": np.dtype("int8"),
    }
    _DTYPE_TO_ARROW_FMT: Dict[Any, bytes] = {v: k for k, v in _ARROW_FMT_TO_DTYPE.items()}
else:
    _ARROW_FMT_TO_DTYPE = {}
    _DTYPE_TO_ARROW_FMT = {}


def pack_validity_bitmap(valid_u8: np.ndarray) -> np.ndarray:
    """Pack a `u8` (0/1) validity mask into an Arrow LSB-first validity bitmap."""
    v = np.ascontiguousarray(valid_u8, dtype=np.uint8)
    n = v.shape[0]
    nbytes = (n + 7) // 8
    out = np.zeros(max(1, nbytes), dtype=np.uint8)
    if n == 0:
        return out
    packed = np.packbits(v != 0, bitorder="little")
    out[: packed.shape[0]] = packed
    return out


def unpack_validity_bitmap(bitmap_ptr: int, length: int, offset: int = 0) -> np.ndarray:
    """Unpack an Arrow LSB-first validity bitmap starting at bit `offset` into `u8` (0/1)."""
    if length <= 0:
        return np.empty(0, dtype=np.uint8)
    if not bitmap_ptr:
        return np.ones(length, dtype=np.uint8)
    total_bits = offset + length
    nbytes = (total_bits + 7) // 8
    raw = (ctypes.c_uint8 * nbytes).from_address(bitmap_ptr)
    buf = np.ctypeslib.as_array(raw)
    bits = np.unpackbits(buf, bitorder="little")[offset : offset + length]
    return np.ascontiguousarray(bits, dtype=np.uint8)


class ArrowColumn:
    """Zero-dependency Arrow C Data Interface column (`__arrow_c_array__`) for primitives & strings.

    Interoperates directly with `pyarrow.array(...)`, `polars.from_arrow(...)`, DuckDB,
    and `nytro.arrow_udf` without requiring PyArrow to be installed.
    """

    def __init__(
        self,
        values: np.ndarray,
        valid: Optional[np.ndarray] = None,
        *,
        offsets: Optional[np.ndarray] = None,
        arrow_format: Optional[bytes] = None,
        offset: int = 0,
        length: Optional[int] = None,
    ) -> None:
        self._offset = int(offset)
        if offsets is not None:
            self._offsets = np.ascontiguousarray(offsets, dtype=np.int32)
            self._data = np.ascontiguousarray(values, dtype=np.uint8)
            self._length = int(length if length is not None else (self._offsets.shape[0] - 1 - self._offset))
            self._fmt = arrow_format or b"u"
            self._values = self._data
        else:
            self._values = np.ascontiguousarray(values)
            self._offsets = None
            self._data = None
            self._length = int(length if length is not None else (self._values.shape[0] - self._offset))
            self._fmt = arrow_format or _DTYPE_TO_ARROW_FMT[self._values.dtype]

        if valid is not None:
            v_arr = np.ascontiguousarray(valid, dtype=np.uint8)
            self._valid_u8 = v_arr
            self._bitmap = pack_validity_bitmap(v_arr)
            self._null_count = int(np.sum(v_arr[self._offset : self._offset + self._length] == 0))
        else:
            self._valid_u8 = None
            self._bitmap = None
            self._null_count = 0

        self._alive_structs: List[Any] = []

    @classmethod
    def from_strings(cls, items: Sequence[Optional[str]]) -> "ArrowColumn":
        """Build an Arrow UTF-8 (`format=b'u'`) column from Python strings & `None` nulls."""
        offsets = np.empty(len(items) + 1, dtype=np.int32)
        valid = np.empty(len(items), dtype=np.uint8)
        chunks: List[bytes] = []
        pos = 0
        for i, s in enumerate(items):
            offsets[i] = pos
            if s is None:
                valid[i] = 0
            else:
                valid[i] = 1
                b = s.encode("utf-8")
                chunks.append(b)
                pos += len(b)
        offsets[len(items)] = pos
        data = np.frombuffer(b"".join(chunks), dtype=np.uint8).copy()
        if data.size == 0:
            data = np.zeros(1, dtype=np.uint8)
        return cls(data, valid=valid if np.any(valid == 0) else None, offsets=offsets, arrow_format=b"u")

    def to_python_strings(self) -> List[Optional[str]]:
        assert self._offsets is not None and self._data is not None, "Not a string ArrowColumn"
        raw = self._data.tobytes()
        out: List[Optional[str]] = []
        for i in range(self._length):
            idx = self._offset + i
            if self._valid_u8 is not None and self._valid_u8[idx] == 0:
                out.append(None)
            else:
                s = int(self._offsets[idx])
                e = int(self._offsets[idx + 1])
                out.append(raw[s:e].decode("utf-8"))
        return out

    def __len__(self) -> int:
        return self._length

    def slice(self, start: int, length: Optional[int] = None) -> "ArrowColumn":
        """Zero-copy Arrow slice view preserving original buffers & advancing `offset`."""
        if start < 0 or start > self._length:
            raise IndexError(f"ArrowColumn slice start={start} out of range [0, {self._length}]")
        rem = self._length - start
        slen = rem if length is None else min(max(0, length), rem)
        return ArrowColumn(
            self._data if self._offsets is not None and self._data is not None else self._values,
            valid=self._valid_u8,
            offset=self._offset + start,
            length=slen,
            offsets=self._offsets,
            arrow_format=self._fmt,
        )

    def __arrow_c_array__(self, requested_schema: Any = None) -> Tuple[Any, Any]:
        sc = _ArrowSchema(self._fmt, None, None, 0, 0, None, None, _RELEASE_SCHEMA_PTR, None)
        bm_ptr = ctypes.c_void_p(int(self._bitmap.ctypes.data)) if self._bitmap is not None else ctypes.c_void_p(0)
        if self._offsets is not None and self._data is not None:
            bufs = (ctypes.c_void_p * 3)(
                bm_ptr,
                ctypes.c_void_p(int(self._offsets.ctypes.data)),
                ctypes.c_void_p(int(self._data.ctypes.data)),
            )
            ar = _ArrowArray(self._length, self._null_count, self._offset, 3, 0, bufs, None, None, _RELEASE_ARRAY_PTR, None)
        else:
            bufs = (ctypes.c_void_p * 2)(
                bm_ptr,
                ctypes.c_void_p(int(self._values.ctypes.data)),
            )
            ar = _ArrowArray(self._length, self._null_count, self._offset, 2, 0, bufs, None, None, _RELEASE_ARRAY_PTR, None)
        # Keep C structs alive for the lifetime of this ArrowColumn
        self._alive_structs.append((sc, ar, bufs))
        return (
            _PyCapsule_New(ctypes.byref(sc), b"arrow_schema", None),
            _PyCapsule_New(ctypes.byref(ar), b"arrow_array", None),
        )


@dataclass
class ExtractedArrowPrimitive:
    values: np.ndarray
    valid: np.ndarray
    null_count: int
    arrow_format: bytes
    _keepalive: Any


@dataclass
class ExtractedArrowString:
    offsets: np.ndarray
    data: np.ndarray
    valid: np.ndarray
    null_count: int
    arrow_format: bytes
    _keepalive: Any


def _array_from_ptr(addr: int, count: int, dtype: np.dtype) -> np.ndarray:
    if count <= 0:
        return np.empty(0, dtype=dtype)
    nbytes = count * dtype.itemsize
    raw = (ctypes.c_uint8 * nbytes).from_address(addr)
    arr = np.frombuffer(raw, dtype=dtype, count=count)
    arr.setflags(write=False)
    return arr


def extract_arrow_primitive(obj: Any) -> ExtractedArrowPrimitive:
    """Zero-copy extract `(values, valid_u8)` from any Arrow C array, Polars Series, PyArrow Array, or NumPy array."""
    if not hasattr(obj, "__arrow_c_array__") and type(obj).__module__.startswith("polars"):
        if hasattr(obj, "to_arrow"):
            try:
                pa_obj = obj.to_arrow()
                if hasattr(pa_obj, "combine_chunks"):
                    pa_obj = pa_obj.combine_chunks()
                if hasattr(pa_obj, "__arrow_c_array__"):
                    return extract_arrow_primitive(pa_obj)
            except Exception:
                pass
        if hasattr(obj, "to_numpy") and hasattr(obj, "is_not_null"):
            null_cnt = int(obj.null_count()) if hasattr(obj, "null_count") else 0
            valid = np.ascontiguousarray(obj.is_not_null().to_numpy(), dtype=np.uint8)
            filled = obj.fill_null(0) if null_cnt > 0 and hasattr(obj, "fill_null") else obj
            arr = np.ascontiguousarray(filled.to_numpy())
            return ExtractedArrowPrimitive(
                values=arr,
                valid=valid,
                null_count=null_cnt,
                arrow_format=_DTYPE_TO_ARROW_FMT[arr.dtype],
                _keepalive=(obj, arr, valid),
            )
    if hasattr(obj, "__arrow_c_array__"):
        tup = obj.__arrow_c_array__()
        if not isinstance(tup, tuple) or len(tup) != 2:
            raise TypeError("Invalid `__arrow_c_array__()` tuple")
        sc_cap, ar_cap = tup
        if not _PyCapsule_IsValid(sc_cap, b"arrow_schema") or not _PyCapsule_IsValid(ar_cap, b"arrow_array"):
            raise TypeError("Invalid Arrow PyCapsules")
        sc = _ArrowSchema.from_address(_PyCapsule_GetPointer(sc_cap, b"arrow_schema"))
        ar = _ArrowArray.from_address(_PyCapsule_GetPointer(ar_cap, b"arrow_array"))
        fmt = sc.format or b""
        if fmt not in _ARROW_FMT_TO_DTYPE:
            raise TypeError(f"Unsupported Arrow primitive format: {fmt!r}")
        if ar.length < 0 or ar.offset < 0 or ar.n_buffers < 2 or not ar.buffers:
            raise ValueError("Invalid Arrow array shape or buffers")
        dt = _ARROW_FMT_TO_DTYPE[fmt]
        data_ptr = ar.buffers[1]
        if ar.length > 0 and not data_ptr:
            raise ValueError("Arrow primitive array has NULL values buffer")
        vals = _array_from_ptr(int(data_ptr) + ar.offset * dt.itemsize, ar.length, dt) if ar.length > 0 else np.empty(0, dtype=dt)
        bm_ptr = int(ar.buffers[0]) if (ar.null_count != 0 and ar.buffers[0]) else 0
        valid = unpack_validity_bitmap(bm_ptr, ar.length, ar.offset)
        return ExtractedArrowPrimitive(
            values=vals,
            valid=valid,
            null_count=int(ar.null_count),
            arrow_format=fmt,
            _keepalive=(obj, tup),
        )

    arr = np.ascontiguousarray(obj)
    if arr.ndim != 1 or arr.dtype not in _DTYPE_TO_ARROW_FMT:
        raise TypeError(f"Expected 1D numeric array or Arrow object, got shape={arr.shape} dtype={arr.dtype}")
    valid = np.ones(arr.shape[0], dtype=np.uint8)
    return ExtractedArrowPrimitive(
        values=arr,
        valid=valid,
        null_count=0,
        arrow_format=_DTYPE_TO_ARROW_FMT[arr.dtype],
        _keepalive=arr,
    )


def extract_arrow_string(obj: Any) -> ExtractedArrowString:
    """Zero-copy extract `(offsets: i32, data: u8, valid: u8)` from an Arrow UTF-8 / Binary array (`u`/`z`)."""
    if not hasattr(obj, "__arrow_c_array__"):
        raise TypeError("Expected an Arrow UTF-8/Binary column supporting `__arrow_c_array__()`")
    tup = obj.__arrow_c_array__()
    sc_cap, ar_cap = tup
    if not _PyCapsule_IsValid(sc_cap, b"arrow_schema") or not _PyCapsule_IsValid(ar_cap, b"arrow_array"):
        raise TypeError("Invalid Arrow string PyCapsules")
    sc = _ArrowSchema.from_address(_PyCapsule_GetPointer(sc_cap, b"arrow_schema"))
    ar = _ArrowArray.from_address(_PyCapsule_GetPointer(ar_cap, b"arrow_array"))
    fmt = sc.format or b""
    if fmt not in (b"u", b"z"):
        raise TypeError(f"Expected 32-bit Arrow UTF-8/Binary (`u`/`z`), got format={fmt!r}")
    if ar.length < 0 or ar.offset < 0 or ar.n_buffers < 3 or not ar.buffers:
        raise ValueError("Invalid Arrow string array buffers/length")
    off_ptr = int(ar.buffers[1])
    dat_ptr = int(ar.buffers[2])
    if not off_ptr:
        raise ValueError("Arrow string array has NULL offsets buffer")
    offsets = _array_from_ptr(off_ptr + ar.offset * 4, ar.length + 1, np.dtype("int32"))
    data_len = int(offsets[-1]) if offsets.size > 0 else 0
    if data_len < 0:
        raise ValueError("Negative Arrow string data length")
    data = _array_from_ptr(dat_ptr, max(1, data_len), np.dtype("uint8")) if dat_ptr else np.zeros(1, dtype=np.uint8)
    bm_ptr = int(ar.buffers[0]) if (ar.null_count != 0 and ar.buffers[0]) else 0
    valid = unpack_validity_bitmap(bm_ptr, ar.length, ar.offset)
    return ExtractedArrowString(
        offsets=offsets,
        data=data,
        valid=valid,
        null_count=int(ar.null_count),
        arrow_format=fmt,
        _keepalive=(obj, tup),
    )


def _audit_no_proof_no_udf(native_fn: Any) -> Dict[str, Any]:
    """Enforce No-Proof-No-UDF: independently re-verify `.pyrcert` via `nytro-check`."""
    meta = nytro.manifest(native_fn)
    checker = nytro._bin_path("nytro-check")
    chk = subprocess.run(
        [checker, meta["cert_path"], "--pyvir", meta["pyvir_path"]],
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0 or "witnesses_bound=true" not in chk.stdout:
        raise nytro.VerificationError(
            f"No-Proof-No-UDF: `nytro-check` rejected `{meta['function']}`: {chk.stderr.strip()}",
            code="UDF_CERT_REJECTED",
        )
    return meta


def verified_udf(
    fn: Optional[Callable[..., Any]] = None,
    *,
    mode: str = "aggregate",
    out_dtype: Any = None,
    cache_dir: Optional[str] = None,
    backend: Optional[str] = None,
) -> Any:
    """1-line decorator turning a `@verified` Python kernel into a zero-copy Arrow/Polars/DuckDB UDF.

    Modes:
      - `"aggregate"`: kernel signature `(vals: Slice[T], valid: Slice[u8], *scalars) -> scalar | Tuple[...]`
      - `"map"`:       kernel signature `(vals: Slice[T], valid: Slice[u8], out: MutSlice[O], *scalars) -> i64`
                       returns an `ArrowColumn` (or `pyarrow.Array` / `polars.Series` when input matches)
                       preserving the exact nullable validity mask!
      - `"string"`:    kernel signature `(offsets: Slice[i32], data: Slice[u8], valid: Slice[u8], out_lens: MutSlice[i32], out_bytes: MutSlice[u8]) -> i64`
                       returns `(lengths_col, transformed_string_col)`!
    """

    def _wrap(target_fn: Callable[..., Any]) -> Any:
        native = target_fn if target_fn in nytro._REGISTRY else nytro.verified(
            target_fn, cache_dir=cache_dir, backend=backend
        )
        proof_meta = _audit_no_proof_no_udf(native)

        def _convert_back(col: ArrowColumn, sample_input: Any) -> Any:
            mod_name = type(sample_input).__module__
            if mod_name.startswith("pyarrow"):
                import pyarrow as pa

                return pa.array(col)
            if mod_name.startswith("polars"):
                import polars as pl

                return pl.from_arrow(col)
            return col

        if mode == "aggregate":
            def udf_agg(col: Any, *extra_args: Any) -> Any:
                ext = extract_arrow_primitive(col)
                return native(ext.values, ext.valid, *extra_args)

            udf_agg.__nytro_proof__ = proof_meta  # type: ignore[attr-defined]
            udf_agg.__nytro_native__ = native  # type: ignore[attr-defined]
            udf_agg.__name__ = getattr(target_fn, "__name__", "verified_udf")
            return udf_agg

        if mode == "map":
            if np is None:
                raise ImportError("nytro.arrow_udf requires numpy (`pip install nytro[numpy]`)")
            dt = np.dtype(out_dtype if out_dtype is not None else np.float64)

            def udf_map(col: Any, *extra_args: Any) -> Any:
                ext = extract_arrow_primitive(col)
                n = ext.values.shape[0]
                out = np.zeros(n, dtype=dt)
                native(ext.values, ext.valid, out, *extra_args)
                res = ArrowColumn(out, valid=ext.valid if ext.null_count != 0 else None)
                return _convert_back(res, col)

            udf_map.__nytro_proof__ = proof_meta  # type: ignore[attr-defined]
            udf_map.__nytro_native__ = native  # type: ignore[attr-defined]
            udf_map.__name__ = getattr(target_fn, "__name__", "verified_udf")
            return udf_map

        if mode == "string":
            def udf_str(col: Any, *extra_args: Any) -> Tuple[ArrowColumn, ArrowColumn]:
                ext = extract_arrow_string(col)
                n = ext.valid.shape[0]
                out_lens = np.zeros(n, dtype=np.int32)
                out_bytes = np.zeros(ext.data.shape[0], dtype=np.uint8)
                native(ext.offsets, ext.data, ext.valid, out_lens, out_bytes, *extra_args)
                lens_col = ArrowColumn(out_lens, valid=ext.valid if ext.null_count != 0 else None)
                str_col = ArrowColumn(
                    out_bytes,
                    valid=ext.valid if ext.null_count != 0 else None,
                    offsets=ext.offsets.copy(),
                    arrow_format=ext.arrow_format,
                )
                return lens_col, str_col

            udf_str.__nytro_proof__ = proof_meta  # type: ignore[attr-defined]
            udf_str.__nytro_native__ = native  # type: ignore[attr-defined]
            udf_str.__name__ = getattr(target_fn, "__name__", "verified_udf")
            return udf_str

        raise ValueError(f"Unsupported verified_udf mode `{mode}` (expected aggregate|map|string)")

    if fn is not None:
        return _wrap(fn)
    return _wrap


class ArrowChunkedColumn:
    """Multi-batch chunked Arrow column (mirrors `pyarrow.ChunkedArray` / Polars chunks)."""

    def __init__(self, chunks: Sequence[Any]) -> None:
        self.chunks: List[Any] = list(chunks)

    def __len__(self) -> int:
        return sum(len(c) for c in self.chunks)

    def iter_chunks(self) -> List[Any]:
        return list(self.chunks)


def apply_chunked_udf(udf_fn: Any, chunked: Any, *extra_args: Any) -> ArrowChunkedColumn:
    """Apply a `@verified_udf(mode='map')` across every chunk of a `ChunkedArray` / `ArrowChunkedColumn`."""
    if not hasattr(udf_fn, "__nytro_proof__"):
        raise TypeError("`udf_fn` must be created with `@nytro.verified_udf`")
    raw_chunks = getattr(chunked, "chunks", None)
    if raw_chunks is None:
        raw_chunks = [chunked]
    out_chunks = [udf_fn(c, *extra_args) for c in raw_chunks if len(c) > 0]
    return ArrowChunkedColumn(out_chunks)


def register_duckdb_udf(con: Any, name: str, udf_fn: Any, return_type: str = "DOUBLE") -> None:
    """Register a `@verified_udf` directly on a DuckDB connection (`type='arrow'`)."""
    if not hasattr(udf_fn, "__nytro_proof__"):
        raise TypeError("`udf_fn` must be created with `@nytro.verified_udf`")
    con.create_function(name, udf_fn, return_type=return_type, type="arrow")


def polars_map_batches(expr: Any, udf_fn: Any, return_dtype: Any = None) -> Any:
    """Attach a `@verified_udf` directly inside a Polars lazy/eager expression via `map_batches`."""
    if not hasattr(udf_fn, "__nytro_proof__"):
        raise TypeError("`udf_fn` must be created with `@nytro.verified_udf`")
    if return_dtype is not None:
        return expr.map_batches(udf_fn, return_dtype=return_dtype)
    return expr.map_batches(udf_fn)
