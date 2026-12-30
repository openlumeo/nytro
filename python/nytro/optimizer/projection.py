"""C source for guarded materialization of the CostTracker usage projection."""

SOURCE = r"""
#include <enumobject.h>

static int projection_exact_string_keys(PyObject *dict) {
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    while (PyDict_Next(dict, &pos, &key, &value))
        if (!PyUnicode_CheckExact(key)) return 0;
    return 1;
}

static int projection_builtin_enumerate_safe(void) {
    PyObject *globals = PyEval_GetGlobals();
    PyObject *builtins = PyEval_GetBuiltins();
    PyObject *value;
    if (globals == NULL || builtins == NULL || !PyDict_CheckExact(globals) ||
        !PyDict_CheckExact(builtins) || !projection_exact_string_keys(globals) ||
        !projection_exact_string_keys(builtins)) return 0;
    value = PyDict_GetItemString(globals, "enumerate");
    if (value == NULL) value = PyDict_GetItemString(builtins, "enumerate");
    return value == (PyObject *)&PyEnum_Type;
}

static int projection_field_is_plain(PyObject *type_dict, const char *name) {
    PyObject *value = PyDict_GetItemString(type_dict, name);
    return value == NULL || Py_TYPE(value)->tp_descr_get == NULL;
}

static int projection_turn_dict(PyObject *turn, PyObject **instance_dict) {
    PyTypeObject *type = Py_TYPE(turn);
    PyObject *type_dict, *mro, *fields;
    if (Py_TYPE((PyObject *)type) != &PyType_Type ||
        !(type->tp_flags & Py_TPFLAGS_HEAPTYPE) || type->tp_dictoffset == 0 ||
        type->tp_getattro != PyObject_GenericGetAttr ||
        type->tp_new != PyBaseObject_Type.tp_new)
        return 0;
    mro = type->tp_mro;
    type_dict = type->tp_dict;
    if (mro == NULL || type_dict == NULL || !PyTuple_CheckExact(mro) ||
        PyTuple_GET_SIZE(mro) != 2 || PyTuple_GET_ITEM(mro, 0) != (PyObject *)type ||
        PyTuple_GET_ITEM(mro, 1) != (PyObject *)&PyBaseObject_Type ||
        !PyDict_CheckExact(type_dict) || !projection_exact_string_keys(type_dict))
        return 0;
    if (PyDict_GetItemString(type_dict, "__getattribute__") != NULL ||
        PyDict_GetItemString(type_dict, "__getattr__") != NULL ||
        !projection_field_is_plain(type_dict, "model") ||
        !projection_field_is_plain(type_dict, "usage") ||
        !projection_field_is_plain(type_dict, "unverified_first")) return 0;
    fields = PyDict_GetItemString(type_dict, "__dataclass_fields__");
    if (fields == NULL || !PyDict_CheckExact(fields) ||
        !projection_exact_string_keys(fields) ||
        PyDict_GetItemString(fields, "model") == NULL ||
        PyDict_GetItemString(fields, "usage") == NULL ||
        PyDict_GetItemString(fields, "unverified_first") == NULL) return 0;
    *instance_dict = PyObject_GenericGetDict(turn, NULL);
    if (*instance_dict == NULL) return -1;
    if (!PyDict_CheckExact(*instance_dict) ||
        !projection_exact_string_keys(*instance_dict)) {
        Py_DECREF(*instance_dict);
        *instance_dict = NULL;
        return 0;
    }
    return 1;
}

/* Guard miss is None and leaves rows unchanged. Success returns an exact list. */
static PyObject *nytro_project(PyObject *self, PyObject *const *args,
                               Py_ssize_t nargs) {
    PyObject *turn, *context, *rows, *thread_id, *fallback, *first_obj;
    PyObject *instance_dict = NULL, *usage, *turn_model, *unverified_obj;
    PyObject *staged = NULL;
    Py_ssize_t usage_len, rows_len;
    int dict_status, unverified;
    (void)self;

    if (nargs != 3 || !is_project_kind(args[0]) ||
        !projection_builtin_enumerate_safe()) Py_RETURN_NONE;
    turn = args[1];
    context = args[2];
    if (!PyTuple_CheckExact(context) || PyTuple_GET_SIZE(context) != 4)
        Py_RETURN_NONE;
    rows = PyTuple_GET_ITEM(context, 0);
    thread_id = PyTuple_GET_ITEM(context, 1);
    fallback = PyTuple_GET_ITEM(context, 2);
    first_obj = PyTuple_GET_ITEM(context, 3);
    if (!PyList_CheckExact(rows) || !PyUnicode_CheckExact(thread_id) ||
        (fallback != Py_None && !PyUnicode_CheckExact(fallback)) ||
        (first_obj != Py_True && first_obj != Py_False)) Py_RETURN_NONE;

    dict_status = projection_turn_dict(turn, &instance_dict);
    if (dict_status < 0) return NULL;
    if (dict_status == 0) Py_RETURN_NONE;
    usage = PyDict_GetItemString(instance_dict, "usage");
    turn_model = PyDict_GetItemString(instance_dict, "model");
    unverified_obj = PyDict_GetItemString(instance_dict, "unverified_first");
    if (usage == NULL || turn_model == NULL || unverified_obj == NULL ||
        !PyList_CheckExact(usage) ||
        (turn_model != Py_None && !PyUnicode_CheckExact(turn_model)) ||
        (unverified_obj != Py_True && unverified_obj != Py_False)) {
        Py_DECREF(instance_dict);
        Py_RETURN_NONE;
    }
    unverified = unverified_obj == Py_True;
    usage_len = PyList_GET_SIZE(usage);
    rows_len = PyList_GET_SIZE(rows);
    if (rows_len > MAX_ROWS || usage_len > MAX_ROWS - rows_len ||
        (unverified && first_obj == Py_False && usage_len != 0)) {
        Py_DECREF(instance_dict);
        Py_RETURN_NONE;
    }

    /* Hold values before snapshot allocation can run GC callbacks. */
    Py_INCREF(usage);
    Py_INCREF(turn_model);
    Py_INCREF(rows);
    Py_INCREF(thread_id);
    Py_INCREF(fallback);
    staged = PyList_GetSlice(usage, 0, usage_len);
    if (staged == NULL) goto error;
    if (!PyList_CheckExact(staged) || PyList_GET_SIZE(staged) != usage_len)
        goto miss;

    for (Py_ssize_t i = 0; i < usage_len; ++i) {
        PyObject *item = PyList_GET_ITEM(staged, i);
        PyObject *override, *counts, *model, *projected;
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 2) goto miss;
        override = PyTuple_GET_ITEM(item, 0);
        counts = PyTuple_GET_ITEM(item, 1);
        if ((override != Py_None && !PyUnicode_CheckExact(override)) ||
            !PyTuple_CheckExact(counts) || PyTuple_GET_SIZE(counts) != 3 ||
            !PyLong_CheckExact(PyTuple_GET_ITEM(counts, 0)) ||
            !PyLong_CheckExact(PyTuple_GET_ITEM(counts, 1)) ||
            !PyLong_CheckExact(PyTuple_GET_ITEM(counts, 2))) goto miss;
        if (override != Py_None) model = override;
        else if (turn_model != Py_None && PyUnicode_GET_LENGTH(turn_model) != 0)
            model = turn_model;
        else model = fallback;
        projected = PyTuple_Pack(3, thread_id, model, counts);
        if (projected == NULL) goto error;
        if (PyObject_GC_IsTracked(projected)) PyObject_GC_UnTrack(projected);
        PyObject *previous = PyList_GET_ITEM(staged, i);
        PyList_SET_ITEM(staged, i, projected);
        Py_DECREF(previous);
    }
    /* Reuse the staged list when the producer's fresh rows list is empty. */
    if (rows_len == 0 && PyList_GET_SIZE(rows) == 0) {
        Py_DECREF(usage);
        Py_DECREF(turn_model);
        Py_DECREF(rows);
        Py_DECREF(thread_id);
        Py_DECREF(fallback);
        Py_DECREF(instance_dict);
        return staged;
    }
    /* Re-verify MAX_ROWS in case GC callbacks mutated rows during staging. */
    if (PyList_GET_SIZE(rows) > MAX_ROWS - usage_len)
        goto miss;
    /* No guard miss is possible after this single commit operation. */
    if (PyList_SetSlice(rows, PyList_GET_SIZE(rows), PyList_GET_SIZE(rows), staged) < 0)
        goto error;
    Py_DECREF(staged);
    Py_DECREF(usage);
    Py_DECREF(turn_model);
    Py_DECREF(thread_id);
    Py_DECREF(fallback);
    Py_DECREF(instance_dict);
    /* Return the existing strong rows reference acquired before staging. */
    return rows;

miss:
    Py_XDECREF(staged);
    Py_DECREF(usage);
    Py_DECREF(turn_model);
    Py_DECREF(rows);
    Py_DECREF(thread_id);
    Py_DECREF(fallback);
    Py_DECREF(instance_dict);
    Py_RETURN_NONE;
error:
    Py_XDECREF(staged);
    Py_DECREF(usage);
    Py_DECREF(turn_model);
    Py_DECREF(rows);
    Py_DECREF(thread_id);
    Py_DECREF(fallback);
    Py_DECREF(instance_dict);
    return NULL;
}
"""
