"""Verified-weighted-loop resume helper to append after adapter C helpers.

``SOURCE`` defines ``run_weighted_resume(rows, chunked)``. A full hit returns an
exact integer; a miss at row zero returns ``None``; a later miss returns
``(completed_prefix_total, exact_list_iterator_at_first_unconsumed_row)``.
"""

SOURCE = r"""
static PyObject *nytro_weighted_resume_at(PyObject *rows, int64_t prefix,
                                          Py_ssize_t index) {
    PyObject *iterator, *setstate, *index_obj, *state_result;
    PyObject *prefix_obj, *result;
    Py_ssize_t n = PyList_GET_SIZE(rows);
    if (index <= 0) Py_RETURN_NONE;
    if (index > n) Py_RETURN_NONE;

    iterator = PyObject_GetIter(rows);
    if (iterator == NULL) return NULL;
    if (!PyIter_Check(iterator)) {
        Py_DECREF(iterator);
        Py_RETURN_NONE;
    }
    setstate = PyObject_GetAttrString(iterator, "__setstate__");
    if (setstate == NULL) {
        if (!PyErr_ExceptionMatches(PyExc_MemoryError)) PyErr_Clear();
        Py_DECREF(iterator);
        if (PyErr_Occurred()) return NULL;
        Py_RETURN_NONE;
    }
    index_obj = PyLong_FromSsize_t(index);
    if (index_obj == NULL) {
        Py_DECREF(setstate);
        Py_DECREF(iterator);
        return NULL;
    }
    state_result = PyObject_CallFunctionObjArgs(setstate, index_obj, NULL);
    Py_DECREF(index_obj);
    Py_DECREF(setstate);
    if (state_result == NULL) {
        if (!PyErr_ExceptionMatches(PyExc_MemoryError)) PyErr_Clear();
        Py_DECREF(iterator);
        if (PyErr_Occurred()) return NULL;
        Py_RETURN_NONE;
    }
    if (state_result != Py_None) {
        Py_DECREF(state_result);
        Py_DECREF(iterator);
        Py_RETURN_NONE;
    }
    Py_DECREF(state_result);

    prefix_obj = make_i64(prefix);
    if (prefix_obj == NULL) {
        Py_DECREF(iterator);
        return NULL;
    }
    result = PyTuple_New(2);
    if (result == NULL) {
        Py_DECREF(prefix_obj);
        Py_DECREF(iterator);
        return NULL;
    }
    PyTuple_SET_ITEM(result, 0, prefix_obj);
    PyTuple_SET_ITEM(result, 1, iterator);
    return result;
}

static int nytro_weighted_resume_decode(PyObject *row, int64_t *x,
                                        int64_t *y) {
    if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 2) return 0;
    if (!read_bounded_int(PyTuple_GET_ITEM(row, 0), x)) return 0;
    if (!read_bounded_int(PyTuple_GET_ITEM(row, 1), y)) return 0;
    return 1;
}

static PyObject *run_weighted_resume(PyObject *rows, int chunked) {
    Py_ssize_t n;
    int64_t sum = 0;
    if (!PyList_CheckExact(rows)) Py_RETURN_NONE;
    n = PyList_GET_SIZE(rows);
    if (n < 0 || n > MAX_ROWS) Py_RETURN_NONE;

    if (!chunked) {
        for (Py_ssize_t i = 0; i < n; ++i) {
            int64_t x, y;
            if (!nytro_weighted_resume_decode(PyList_GET_ITEM(rows, i), &x, &y))
                return nytro_weighted_resume_at(rows, sum, i);
            if (!weighted_guarded(&sum, x, y))
                return nytro_weighted_resume_at(rows, sum, i);
        }
        return make_i64(sum);
    }

    for (Py_ssize_t base = 0; base < n; base += CHUNK_ROWS) {
        int64_t scratch[CHUNK_ROWS][2];
        Py_ssize_t end = base + CHUNK_ROWS;
        if (end > n) end = n;
        /* A decode miss leaves this entire chunk uncommitted. */
        for (Py_ssize_t i = base; i < end; ++i) {
            if (!nytro_weighted_resume_decode(PyList_GET_ITEM(rows, i),
                                              &scratch[i - base][0],
                                              &scratch[i - base][1]))
                return nytro_weighted_resume_at(rows, sum, base);
        }
        /* Arithmetic guard misses resume at the first unconsumed row. */
        for (Py_ssize_t i = base; i < end; ++i) {
            if (!weighted_guarded(&sum, scratch[i - base][0],
                                  scratch[i - base][1]))
                return nytro_weighted_resume_at(rows, sum, i);
        }
    }
    return make_i64(sum);
}
"""
