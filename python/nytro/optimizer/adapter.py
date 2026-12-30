"""C extension source template for the verified loop adapter.

The build step must prepend the independently proof-checked scalar functions
before compiling ``SOURCE``. This module does not build or load an extension.
"""

from .projection import SOURCE as PROJECTION_SOURCE
from .resume import SOURCE as RESUME_SOURCE

SOURCE = r"""#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

/* Proof-backed definitions are prepended by the build step. */

#define MAX_ROWS ((Py_ssize_t)1000000)
#define MAX_VALUE INT64_C(1000000000)
#define MAX_SUM INT64_C(4000000000000000000)
#define CHUNK_ROWS ((Py_ssize_t)256)

enum loop_kind { LOOP_PRICE, LOOP_SUM, LOOP_WEIGHTED, LOOP_VALID, LOOP_COUNT };

static PyObject *nytro_project(PyObject *, PyObject *const *, Py_ssize_t);
static PyObject *run_weighted_resume(PyObject *, int);

static int read_exact_i64(PyObject *obj, int64_t *out) {
    long long value;
    if (!PyLong_CheckExact(obj)) return 0;
#if PY_VERSION_HEX >= 0x030C0000
    if (PyUnstable_Long_IsCompact((const PyLongObject *)obj)) {
        value = (long long)PyUnstable_Long_CompactValue((const PyLongObject *)obj);
    } else {
        value = PyLong_AsLongLong(obj);
        if (value == -1 && PyErr_Occurred()) { PyErr_Clear(); return 0; }
    }
#else
    value = PyLong_AsLongLong(obj);
    if (value == -1 && PyErr_Occurred()) { PyErr_Clear(); return 0; }
#endif
    *out = (int64_t)value;
    return 1;
}

static int read_bounded_int(PyObject *obj, int64_t *out) {
    if (!read_exact_i64(obj, out)) return 0;
    return *out >= 0 && *out <= MAX_VALUE;
}

static int read_price_int(PyObject *obj, int64_t *out) {
    if (!read_exact_i64(obj, out)) return 0;
    return *out >= 0 && *out <= INT64_C(10000000);
}

static int read_valid_int(PyObject *obj, int64_t *out) {
    if (!read_exact_i64(obj, out)) return 0;
    return *out >= -MAX_VALUE && *out <= MAX_VALUE;
}

static int exact_unicode_keys(PyObject *dict) {
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    while (PyDict_Next(dict, &pos, &key, &value))
        if (!PyUnicode_CheckExact(key)) return 0;
    return 1;
}

static int pricing_builtins_safe(void) {
    PyObject *globals = PyEval_GetGlobals();
    PyObject *builtins = PyEval_GetBuiltins();
    const char *names[] = {"type", "str", "int"};
    PyObject *expected[] = {(PyObject *)&PyType_Type,
                            (PyObject *)&PyUnicode_Type,
                            (PyObject *)&PyLong_Type};
    if (globals == NULL || builtins == NULL ||
        !PyDict_CheckExact(globals) || !PyDict_CheckExact(builtins) ||
        !exact_unicode_keys(globals) || !exact_unicode_keys(builtins)) return 0;
    for (int i = 0; i < 3; ++i) {
        PyObject *value = PyDict_GetItemString(globals, names[i]);
        if (value == NULL) value = PyDict_GetItemString(builtins, names[i]);
        if (value != expected[i]) return 0;
    }
    return 1;
}

static int add_guarded(int64_t *sum, int64_t value) {
    if (value < 0 || value > MAX_VALUE || *sum < 0 || *sum > MAX_SUM) return 0;
    int64_t next = opt_add(*sum, value);
    if (next > MAX_SUM) return 0;
    *sum = next;
    return 1;
}

static int weighted_guarded(int64_t *sum, int64_t x, int64_t y) {
    if (x < 0 || x > MAX_VALUE || y < 0 || y > MAX_VALUE ||
        *sum < 0 || *sum > MAX_SUM) return 0;
    /* The verified scalar bounds the signed operation; enforce accumulator cap. */
    int64_t next = opt_weighted(*sum, x, y);
    if (next > MAX_SUM) return 0;
    *sum = next;
    return 1;
}

static PyObject *make_i64(int64_t value) {
    return PyLong_FromLongLong((long long)value);
}

/* Returns 1 on decoded input, 0 on a guard miss, and -1 on a real Python error. */
static int decode_row(enum loop_kind kind, PyObject *row, PyObject *arg,
                      int64_t decoded[3]) {
    if (kind == LOOP_PRICE) {
        PyObject *name, *triple;
        int equal;
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 3) return 0;
        name = PyTuple_GET_ITEM(row, 1);
        triple = PyTuple_GET_ITEM(row, 2);
        if (!PyUnicode_CheckExact(name) || !PyTuple_CheckExact(triple) ||
            PyTuple_GET_SIZE(triple) != 3) return 0;
        equal = PyObject_RichCompareBool(name, arg, Py_EQ);
        if (equal < 0) return -1;
        if (!equal) return 0;
        for (int col = 0; col < 3; ++col)
            if (!read_price_int(PyTuple_GET_ITEM(triple, col), &decoded[col])) return 0;
        return 1;
    }
    return read_bounded_int(row, &decoded[0]);
}

static int consume_row(enum loop_kind kind, const int64_t decoded[3],
                       int64_t limit, int64_t sums[3]) {
    if (kind == LOOP_PRICE) {
        for (int col = 0; col < 3; ++col)
            if (!add_guarded(&sums[col], decoded[col])) return 0;
        return 1;
    }
    if (kind == LOOP_COUNT)
        sums[0] = opt_add(sums[0], (int64_t)opt_match(decoded[0], limit));
    else
        return add_guarded(&sums[0], decoded[0]);
    return 1;
}

static PyObject *finish_result(enum loop_kind kind, int64_t sums[3]) {
    if (kind == LOOP_VALID) Py_RETURN_TRUE;
    if (kind == LOOP_PRICE) {
        PyObject *result = PyTuple_New(3);
        if (result == NULL) return NULL;
        for (int col = 0; col < 3; ++col) {
            PyObject *v = make_i64(sums[col]);
            if (v == NULL) { Py_DECREF(result); return NULL; }
            PyTuple_SET_ITEM(result, col, v);
        }
        return result;
    }
    return make_i64(sums[0]);
}

static PyObject *run_direct(enum loop_kind kind, PyObject *rows, PyObject *arg,
                            int64_t limit, int64_t sums[3]) {
    Py_ssize_t n = PyList_GET_SIZE(rows);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *row = PyList_GET_ITEM(rows, i);
        int64_t decoded[3] = {0, 0, 0};
        int status = decode_row(kind, row, arg, decoded);
        if (status < 0) return NULL;
        if (status == 0 || !consume_row(kind, decoded, limit, sums)) Py_RETURN_NONE;
    }
    return finish_result(kind, sums);
}

static PyObject *run_count_direct(PyObject *rows, int64_t limit,
                                  int64_t sums[3]) {
    Py_ssize_t n = PyList_GET_SIZE(rows);
    for (Py_ssize_t i = 0; i < n; ++i) {
        int64_t x;
        if (!read_bounded_int(PyList_GET_ITEM(rows, i), &x)) Py_RETURN_NONE;
        sums[0] = opt_add(sums[0], (int64_t)opt_match(x, limit));
    }
    return make_i64(sums[0]);
}

static PyObject *run_valid_direct(PyObject *rows, int64_t limit) {
    Py_ssize_t n = PyList_GET_SIZE(rows);
    for (Py_ssize_t i = 0; i < n; ++i) {
        int64_t x;
        if (!read_valid_int(PyList_GET_ITEM(rows, i), &x)) Py_RETURN_NONE;
        if (!opt_valid(x, limit)) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

static PyObject *run_chunked(enum loop_kind kind, PyObject *rows, PyObject *arg,
                             int64_t limit, int64_t sums[3]) {
    Py_ssize_t n = PyList_GET_SIZE(rows);
    for (Py_ssize_t base = 0; base < n; base += CHUNK_ROWS) {
        int64_t scratch[CHUNK_ROWS][3];
        Py_ssize_t end = base + CHUNK_ROWS;
        if (end > n) end = n;
        for (Py_ssize_t i = base; i < end; ++i) {
            int status = decode_row(kind, PyList_GET_ITEM(rows, i), arg, scratch[i - base]);
            if (status < 0) return NULL;
            if (status == 0) Py_RETURN_NONE;
        }
        for (Py_ssize_t i = 0; i < end - base; ++i)
            if (!consume_row(kind, scratch[i], limit, sums)) Py_RETURN_NONE;
    }
    return finish_result(kind, sums);
}

static PyObject *run_rows(enum loop_kind kind, PyObject *rows, PyObject *arg,
                          int chunked) {
    Py_ssize_t n;
    int64_t limit = 0, sums[3] = {0, 0, 0};
    if (!PyList_CheckExact(rows)) Py_RETURN_NONE;
    n = PyList_GET_SIZE(rows);
    if (n > MAX_ROWS) Py_RETURN_NONE;
    if (kind == LOOP_PRICE) {
        if (!PyUnicode_CheckExact(arg) || !pricing_builtins_safe()) Py_RETURN_NONE;
    } else if (kind == LOOP_VALID || kind == LOOP_COUNT) {
        if (!read_bounded_int(arg, &limit)) Py_RETURN_NONE;
    }
    if (kind == LOOP_WEIGHTED) return run_weighted_resume(rows, chunked);
    if (kind == LOOP_VALID) return run_valid_direct(rows, limit);
    if (kind == LOOP_COUNT && !chunked) return run_count_direct(rows, limit, sums);
    if (chunked) return run_chunked(kind, rows, arg, limit, sums);
    return run_direct(kind, rows, arg, limit, sums);
}

static int parse_kind(PyObject *obj, enum loop_kind *kind) {
    Py_ssize_t len;
    const char *text;
    if (!PyUnicode_CheckExact(obj) || PyUnicode_KIND(obj) != PyUnicode_1BYTE_KIND)
        return 0;
    len = PyUnicode_GET_LENGTH(obj);
    text = (const char *)PyUnicode_1BYTE_DATA(obj);
    if (len == 3 && memcmp(text, "sum", 3) == 0) *kind = LOOP_SUM;
    else if (len == 5 && memcmp(text, "price", 5) == 0) *kind = LOOP_PRICE;
    else if (len == 8 && memcmp(text, "weighted", 8) == 0) *kind = LOOP_WEIGHTED;
    else if (len == 5 && memcmp(text, "valid", 5) == 0) *kind = LOOP_VALID;
    else if (len == 5 && memcmp(text, "count", 5) == 0) *kind = LOOP_COUNT;
    else return 0;
    return 1;
}

static int tracing_active(void) {
    PyThreadState *state = PyThreadState_Get();
    return state->c_tracefunc != NULL || state->c_profilefunc != NULL;
}

static int is_project_kind(PyObject *obj) {
    return PyUnicode_CheckExact(obj) &&
        PyUnicode_KIND(obj) == PyUnicode_1BYTE_KIND &&
        PyUnicode_GET_LENGTH(obj) == 7 &&
        memcmp(PyUnicode_1BYTE_DATA(obj), "project", 7) == 0;
}

static PyObject *nytro_run_fast(PyObject *self, PyObject *const *args,
                                Py_ssize_t nargs, int chunked) {
    enum loop_kind kind;
    (void)self;
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "expected run(kind, rows, arg)");
        return NULL;
    }
    if (tracing_active()) Py_RETURN_NONE;
    if (!parse_kind(args[0], &kind)) {
        if (is_project_kind(args[0])) return nytro_project(self, args, nargs);
        Py_RETURN_NONE;
    }
    return run_rows(kind, args[1], args[2], chunked);
}

static PyObject *nytro_direct(PyObject *self, PyObject *const *args,
                              Py_ssize_t nargs) {
    return nytro_run_fast(self, args, nargs, 0);
}

static PyObject *nytro_chunk(PyObject *self, PyObject *const *args,
                             Py_ssize_t nargs) {
    return nytro_run_fast(self, args, nargs, 1);
}

static PyMethodDef methods[] = {
    {"direct", (PyCFunction)nytro_direct, METH_FASTCALL, "Run a direct guarded optimizer loop."},
    {"chunk", (PyCFunction)nytro_chunk, METH_FASTCALL, "Run a chunked guarded optimizer loop."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_nytro_loops", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__nytro_loops(void) { return PyModule_Create(&module); }
"""

SOURCE = SOURCE + "\n" + RESUME_SOURCE + "\n" + PROJECTION_SOURCE
