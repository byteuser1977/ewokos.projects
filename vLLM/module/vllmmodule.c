/*
 * vllmmodule.c - CPython extension `_vllm` for the EwokOS vLLM subset.
 *
 * Dlopen'd extension: built as _vllm.<SOABI>.so into lib-dynload by the
 * python3.12 port's explicit vllm-ext target, driven from projects/vLLM's
 * Makefile.  Thin bridge over projects/llm's
 * board-verified libllmgguf.a (GGUF parse + dequantize) and libllmtok.a
 * (gpt2/llama/gemma4 tokenizers + chat templates).  The pure-Python vllm
 * package turns the returned fp32 buffers into torch tensors.
 */
#include <Python.h>
#include <gguf.h>
#include <tok.h>
#include <stdlib.h>
#include <string.h>

#define GGUF_CAPSULE "vllm.gguf"
#define TOK_CAPSULE  "vllm.tok"
#define META_ARRAY_CAP 1024   /* skip huge arrays (vocab/merges stay in C) */

/* --- helpers ----------------------------------------------------------- */

static gguf_context *get_gguf(PyObject *cap)
{
    gguf_context *g = (gguf_context *)PyCapsule_GetPointer(cap, GGUF_CAPSULE);
    return g;   /* NULL + PyErr set by PyCapsule on mismatch */
}

static tok *get_tok(PyObject *cap)
{
    return (tok *)PyCapsule_GetPointer(cap, TOK_CAPSULE);
}

static void gguf_destructor(PyObject *cap)
{
    gguf_context *g = (gguf_context *)PyCapsule_GetPointer(cap, GGUF_CAPSULE);
    if (g)
        gguf_close(g);
}

static void tok_destructor(PyObject *cap)
{
    tok *t = (tok *)PyCapsule_GetPointer(cap, TOK_CAPSULE);
    if (t)
        tok_free(t);
}

/* --- GGUF metadata ------------------------------------------------------ */

static PyObject *kv_to_py(const gguf_kv *kv)
{
    switch (kv->type) {
    case GGUF_TYPE_UINT8:   return PyLong_FromUnsignedLong(kv->v.u8);
    case GGUF_TYPE_INT8:    return PyLong_FromLong(kv->v.i8);
    case GGUF_TYPE_UINT16:  return PyLong_FromUnsignedLong(kv->v.u16);
    case GGUF_TYPE_INT16:   return PyLong_FromLong(kv->v.i16);
    case GGUF_TYPE_UINT32:  return PyLong_FromUnsignedLong(kv->v.u32);
    case GGUF_TYPE_INT32:   return PyLong_FromLong(kv->v.i32);
    case GGUF_TYPE_UINT64:  return PyLong_FromUnsignedLongLong(kv->v.u64);
    case GGUF_TYPE_INT64:   return PyLong_FromLongLong(kv->v.i64);
    case GGUF_TYPE_FLOAT32: return PyFloat_FromDouble(kv->v.f32);
    case GGUF_TYPE_FLOAT64: return PyFloat_FromDouble(kv->v.f64);
    case GGUF_TYPE_BOOL:    return PyBool_FromLong(kv->v.boolean);
    case GGUF_TYPE_STRING:  return PyUnicode_FromString(kv->v.str);
    case GGUF_TYPE_ARRAY: {
        if (kv->v.arr.count > META_ARRAY_CAP)
            Py_RETURN_NONE;     /* vocab/scores/merges: consumed in C */
        PyObject *list = PyList_New(0);
        if (!list)
            return NULL;
        for (uint64_t i = 0; i < kv->v.arr.count; i++) {
            PyObject *item = NULL;
            if (kv->v.arr.elem_type == GGUF_TYPE_STRING) {
                item = PyUnicode_FromString(
                    ((const char *const *)kv->v.arr.data)[i]);
            } else {
                gguf_kv elem;
                memset(&elem, 0, sizeof(elem));
                elem.type = kv->v.arr.elem_type;
                const void *p = (const char *)kv->v.arr.data +
                    i * (kv->v.arr.elem_type == GGUF_TYPE_UINT8 ? 1 :
                         kv->v.arr.elem_type == GGUF_TYPE_INT8 ? 1 :
                         kv->v.arr.elem_type == GGUF_TYPE_UINT16 ? 2 :
                         kv->v.arr.elem_type == GGUF_TYPE_INT16 ? 2 :
                         kv->v.arr.elem_type == GGUF_TYPE_UINT32 ? 4 :
                         kv->v.arr.elem_type == GGUF_TYPE_INT32 ? 4 :
                         kv->v.arr.elem_type == GGUF_TYPE_FLOAT32 ? 4 :
                         kv->v.arr.elem_type == GGUF_TYPE_BOOL ? 1 :
                         kv->v.arr.elem_type == GGUF_TYPE_UINT64 ? 8 :
                         kv->v.arr.elem_type == GGUF_TYPE_INT64 ? 8 : 8);
                switch (elem.type) {
                case GGUF_TYPE_UINT8:  elem.v.u8 = *(const uint8_t *)p; break;
                case GGUF_TYPE_INT8:   elem.v.i8 = *(const int8_t *)p; break;
                case GGUF_TYPE_UINT16: elem.v.u16 = *(const uint16_t *)p; break;
                case GGUF_TYPE_INT16:  elem.v.i16 = *(const int16_t *)p; break;
                case GGUF_TYPE_UINT32: elem.v.u32 = *(const uint32_t *)p; break;
                case GGUF_TYPE_INT32:  elem.v.i32 = *(const int32_t *)p; break;
                case GGUF_TYPE_FLOAT32:elem.v.f32 = *(const float *)p; break;
                case GGUF_TYPE_BOOL:   elem.v.boolean = *(const uint8_t *)p; break;
                case GGUF_TYPE_UINT64: elem.v.u64 = *(const uint64_t *)p; break;
                case GGUF_TYPE_INT64:  elem.v.i64 = *(const int64_t *)p; break;
                case GGUF_TYPE_FLOAT64:elem.v.f64 = *(const double *)p; break;
                default:
                    Py_DECREF(list);
                    PyErr_SetString(PyExc_ValueError,
                                    "unsupported GGUF array element type");
                    return NULL;
                }
                item = kv_to_py(&elem);
            }
            if (!item || PyList_Append(list, item) < 0) {
                Py_XDECREF(item);
                Py_DECREF(list);
                return NULL;
            }
            Py_DECREF(item);
        }
        return list;
    }
    default:
        Py_RETURN_NONE;
    }
}

static PyObject *f_gguf_open(PyObject *self, PyObject *args)
{
    const char *path;
    if (!PyArg_ParseTuple(args, "s", &path))
        return NULL;
    gguf_context *g = gguf_open(path);
    if (!g) {
        PyErr_Format(PyExc_ValueError, "cannot open GGUF file %s", path);
        return NULL;
    }
    return PyCapsule_New(g, GGUF_CAPSULE, gguf_destructor);
}

static PyObject *f_gguf_meta(PyObject *self, PyObject *args)
{
    PyObject *cap;
    if (!PyArg_ParseTuple(args, "O", &cap))
        return NULL;
    gguf_context *g = get_gguf(cap);
    if (!g)
        return NULL;
    PyObject *dict = PyDict_New();
    if (!dict)
        return NULL;
    for (uint64_t i = 0; i < g->n_kv; i++) {
        PyObject *val = kv_to_py(&g->kv[i]);
        if (!val) {
            Py_DECREF(dict);
            return NULL;
        }
        if (val != Py_None &&
            PyDict_SetItemString(dict, g->kv[i].key, val) < 0) {
            Py_DECREF(val);
            Py_DECREF(dict);
            return NULL;
        }
        Py_DECREF(val);
    }
    return dict;
}

static PyObject *f_gguf_tensors(PyObject *self, PyObject *args)
{
    PyObject *cap;
    if (!PyArg_ParseTuple(args, "O", &cap))
        return NULL;
    gguf_context *g = get_gguf(cap);
    if (!g)
        return NULL;
    PyObject *list = PyList_New(0);
    if (!list)
        return NULL;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        const gguf_tensor_info *ti = &g->tensors[i];
        PyObject *dims = PyTuple_New(ti->n_dims);
        if (!dims) {
            Py_DECREF(list);
            return NULL;
        }
        for (uint32_t d = 0; d < ti->n_dims; d++)
            PyTuple_SET_ITEM(dims, d, PyLong_FromUnsignedLongLong(ti->dims[d]));
        PyObject *info = Py_BuildValue("{s:s,s:I,s:O,s:K}",
                                       "name", ti->name,
                                       "type", ti->type,
                                       "dims", dims,
                                       "nbytes", gguf_tensor_nbytes(ti));
        Py_DECREF(dims);
        if (!info || PyList_Append(list, info) < 0) {
            Py_XDECREF(info);
            Py_DECREF(list);
            return NULL;
        }
        Py_DECREF(info);
    }
    return list;
}

/* read one tensor, dequantized to fp32 (flat row-major bytes) */
static PyObject *f_gguf_read_f32(PyObject *self, PyObject *args)
{
    PyObject *cap;
    const char *name;
    if (!PyArg_ParseTuple(args, "Os", &cap, &name))
        return NULL;
    gguf_context *g = get_gguf(cap);
    if (!g)
        return NULL;
    const gguf_tensor_info *ti = gguf_tensor_find(g, name);
    if (!ti) {
        PyErr_Format(PyExc_KeyError, "no GGUF tensor %s", name);
        return NULL;
    }
    uint64_t n = gguf_n_elements(ti);
    uint64_t raw_n = gguf_tensor_nbytes(ti);
    void *raw = malloc(raw_n ? raw_n : 1);
    float *out = malloc((size_t)n * sizeof(float));
    if (!raw || !out) {
        free(raw);
        free(out);
        return PyErr_NoMemory();
    }
    if (gguf_tensor_read(g, ti, 0, raw, raw_n) != 0 ||
        ggml_dequantize(ti->type, raw, out, n) != 0) {
        free(raw);
        free(out);
        PyErr_Format(PyExc_ValueError,
                     "tensor %s: read/dequantize failed (type %s)",
                     name, ggml_type_name(ti->type));
        return NULL;
    }
    free(raw);
    PyObject *bytes = PyBytes_FromStringAndSize((const char *)out,
                                                (Py_ssize_t)(n * 4));
    free(out);
    return bytes;
}

/* raw payload bytes (quantized convergence phase) */
static PyObject *f_gguf_read_raw(PyObject *self, PyObject *args)
{
    PyObject *cap;
    const char *name;
    if (!PyArg_ParseTuple(args, "Os", &cap, &name))
        return NULL;
    gguf_context *g = get_gguf(cap);
    if (!g)
        return NULL;
    const gguf_tensor_info *ti = gguf_tensor_find(g, name);
    if (!ti) {
        PyErr_Format(PyExc_KeyError, "no GGUF tensor %s", name);
        return NULL;
    }
    uint64_t raw_n = gguf_tensor_nbytes(ti);
    void *raw = malloc(raw_n ? raw_n : 1);
    if (!raw)
        return PyErr_NoMemory();
    if (gguf_tensor_read(g, ti, 0, raw, raw_n) != 0) {
        free(raw);
        PyErr_Format(PyExc_ValueError, "tensor %s: read failed", name);
        return NULL;
    }
    PyObject *bytes = PyBytes_FromStringAndSize((const char *)raw,
                                                (Py_ssize_t)raw_n);
    free(raw);
    return bytes;
}

/* raw payload of a row range [row_start, row_start+row_count) of a 2-D
 * tensor, for chunked device upload that never holds the whole table in
 * the host heap.  Rows are ggml ne order: dims[1] is the row count. */
static PyObject *f_gguf_read_raw_rows(PyObject *self, PyObject *args)
{
    PyObject *cap;
    const char *name;
    unsigned long long row_start, row_count;
    if (!PyArg_ParseTuple(args, "OsKK", &cap, &name, &row_start, &row_count))
        return NULL;
    gguf_context *g = get_gguf(cap);
    if (!g)
        return NULL;
    const gguf_tensor_info *ti = gguf_tensor_find(g, name);
    if (!ti) {
        PyErr_Format(PyExc_KeyError, "no GGUF tensor %s", name);
        return NULL;
    }
    if (ti->n_dims < 2) {
        PyErr_Format(PyExc_ValueError, "tensor %s is not 2-D", name);
        return NULL;
    }
    uint64_t raw_n = gguf_tensor_nbytes(ti);
    uint64_t nrows = ti->dims[1];
    if (nrows == 0 || raw_n % nrows != 0) {
        PyErr_Format(PyExc_ValueError, "tensor %s: bad row layout", name);
        return NULL;
    }
    uint64_t row_bytes = raw_n / nrows;
    if (row_start >= nrows) {
        PyErr_Format(PyExc_ValueError, "tensor %s: row_start out of range",
                     name);
        return NULL;
    }
    if (row_count > nrows - row_start)
        row_count = nrows - row_start;
    uint64_t off = row_start * row_bytes;
    uint64_t read_n = row_count * row_bytes;
    void *raw = malloc(read_n ? read_n : 1);
    if (!raw)
        return PyErr_NoMemory();
    if (gguf_tensor_read(g, ti, off, raw, read_n) != 0) {
        free(raw);
        PyErr_Format(PyExc_ValueError, "tensor %s: row read failed", name);
        return NULL;
    }
    PyObject *bytes = PyBytes_FromStringAndSize((const char *)raw,
                                                (Py_ssize_t)read_n);
    free(raw);
    return bytes;
}

static PyObject *f_tok_load(PyObject *self, PyObject *args)
{
    PyObject *cap;
    if (!PyArg_ParseTuple(args, "O", &cap))
        return NULL;
    gguf_context *g = get_gguf(cap);
    if (!g)
        return NULL;
    tok *t = tok_load(g);
    if (!t) {
        PyErr_SetString(PyExc_ValueError, "GGUF has no usable tokenizer");
        return NULL;
    }
    return PyCapsule_New(t, TOK_CAPSULE, tok_destructor);
}

static PyObject *f_tok_info(PyObject *self, PyObject *args)
{
    PyObject *cap;
    if (!PyArg_ParseTuple(args, "O", &cap))
        return NULL;
    tok *t = get_tok(cap);
    if (!t)
        return NULL;
    return Py_BuildValue("{s:i,s:i,s:i,s:i}",
                         "n_vocab", tok_n_vocab(t),
                         "bos", tok_bos(t),
                         "eos", tok_eos(t),
                         "is_spm", tok_is_spm(t));
}

static PyObject *f_tok_encode(PyObject *self, PyObject *args)
{
    PyObject *cap;
    const char *text;
    if (!PyArg_ParseTuple(args, "Os", &cap, &text))
        return NULL;
    tok *t = get_tok(cap);
    if (!t)
        return NULL;
    int cap_n = 1024;
    int32_t *ids = malloc((size_t)cap_n * sizeof(int32_t));
    if (!ids)
        return PyErr_NoMemory();
    int n;
    while ((n = tok_encode(t, text, ids, cap_n)) < 0) {
        if (cap_n >= (1 << 22)) {
            free(ids);
            PyErr_SetString(PyExc_ValueError, "tok_encode overflow");
            return NULL;
        }
        cap_n *= 2;
        int32_t *bigger = realloc(ids, (size_t)cap_n * sizeof(int32_t));
        if (!bigger) {
            free(ids);
            return PyErr_NoMemory();
        }
        ids = bigger;
    }
    PyObject *list = PyList_New(n);
    if (!list) {
        free(ids);
        return NULL;
    }
    for (int i = 0; i < n; i++)
        PyList_SET_ITEM(list, i, PyLong_FromLong(ids[i]));
    free(ids);
    return list;
}

static PyObject *f_tok_decode(PyObject *self, PyObject *args)
{
    PyObject *cap, *ids_obj;
    if (!PyArg_ParseTuple(args, "OO", &cap, &ids_obj))
        return NULL;
    tok *t = get_tok(cap);
    if (!t)
        return NULL;
    PyObject *seq = PySequence_Fast(ids_obj, "ids must be a sequence");
    if (!seq)
        return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    int32_t *ids = malloc((size_t)(n ? n : 1) * sizeof(int32_t));
    if (!ids) {
        Py_DECREF(seq);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < n; i++)
        ids[i] = (int32_t)PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, i));
    Py_DECREF(seq);
    if (PyErr_Occurred()) {
        free(ids);
        return NULL;
    }
    int cap_n = 4096;
    char *out = malloc((size_t)cap_n);
    if (!out) {
        free(ids);
        return PyErr_NoMemory();
    }
    int len;
    while ((len = tok_decode(t, ids, (int)n, out, cap_n)) < 0) {
        if (cap_n >= (1 << 24)) {
            free(ids);
            free(out);
            PyErr_SetString(PyExc_ValueError, "tok_decode overflow");
            return NULL;
        }
        cap_n *= 2;
        char *bigger = realloc(out, (size_t)cap_n);
        if (!bigger) {
            free(ids);
            free(out);
            return PyErr_NoMemory();
        }
        out = bigger;
    }
    free(ids);
    PyObject *str = PyUnicode_DecodeUTF8(out, len, "replace");
    free(out);
    return str;
}

static PyObject *f_tok_chat(PyObject *self, PyObject *args)
{
    PyObject *cap, *msgs_obj;
    int style, gen_prompt;
    if (!PyArg_ParseTuple(args, "OiOi", &cap, &style, &msgs_obj, &gen_prompt))
        return NULL;
    tok *t = get_tok(cap);
    if (!t)
        return NULL;
    PyObject *seq = PySequence_Fast(msgs_obj, "messages must be a sequence");
    if (!seq)
        return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    tok_msg *msgs = calloc((size_t)(n ? n : 1), sizeof(tok_msg));
    if (!msgs) {
        Py_DECREF(seq);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *m = PySequence_Fast_GET_ITEM(seq, i);
        PyObject *role = PyDict_GetItemString(m, "role");
        PyObject *content = PyDict_GetItemString(m, "content");
        if (!role || !content) {
            free(msgs);
            Py_DECREF(seq);
            PyErr_SetString(PyExc_ValueError,
                            "message needs role and content");
            return NULL;
        }
        msgs[i].role = PyUnicode_AsUTF8(role);
        msgs[i].content = PyUnicode_AsUTF8(content);
        if (!msgs[i].role || !msgs[i].content) {
            free(msgs);
            Py_DECREF(seq);
            return NULL;
        }
    }
    Py_DECREF(seq);
    int cap_n = 8192;
    char *out = malloc((size_t)cap_n);
    if (!out) {
        free(msgs);
        return PyErr_NoMemory();
    }
    int len;
    while ((len = tok_chat(t, style, msgs, (int)n, gen_prompt, out, cap_n)) < 0) {
        if (cap_n >= (1 << 24)) {
            free(msgs);
            free(out);
            PyErr_SetString(PyExc_ValueError, "tok_chat overflow");
            return NULL;
        }
        cap_n *= 2;
        char *bigger = realloc(out, (size_t)cap_n);
        if (!bigger) {
            free(msgs);
            free(out);
            return PyErr_NoMemory();
        }
        out = bigger;
    }
    free(msgs);
    PyObject *str = PyUnicode_FromStringAndSize(out, len);
    free(out);
    return str;
}

/* --- module ------------------------------------------------------------- */

/* quantize fp32 bytes to Q4_K super-blocks (n % 256 == 0); test/fixture aid
 * wrapping the board-verified ggml_quantize_q4_K. */
static PyObject *f_quantize_q4_k(PyObject *self, PyObject *args)
{
    PyObject *obj;
    if (!PyArg_ParseTuple(args, "O", &obj))
        return NULL;
    Py_buffer buf;
    if (PyObject_GetBuffer(obj, &buf, PyBUF_SIMPLE) < 0)
        return NULL;
    int64_t n = buf.len / 4;
    if (n % 256 != 0) {
        PyBuffer_Release(&buf);
        PyErr_SetString(PyExc_ValueError, "quantize_q4_k: numel % 256 != 0");
        return NULL;
    }
    size_t out_n = (size_t)(n / 256) * 144;
    uint8_t *out = malloc(out_n ? out_n : 1);
    if (!out) {
        PyBuffer_Release(&buf);
        return PyErr_NoMemory();
    }
    ggml_quantize_q4_K((const float *)buf.buf, out, n);
    PyBuffer_Release(&buf);
    PyObject *bytes = PyBytes_FromStringAndSize((const char *)out,
                                                (Py_ssize_t)out_n);
    free(out);
    return bytes;
}

static PyMethodDef module_methods[] = {
    {"gguf_open", f_gguf_open, METH_VARARGS, NULL},
    {"gguf_meta", f_gguf_meta, METH_VARARGS, NULL},
    {"gguf_tensors", f_gguf_tensors, METH_VARARGS, NULL},
    {"gguf_read_f32", f_gguf_read_f32, METH_VARARGS, NULL},
    {"gguf_read_raw", f_gguf_read_raw, METH_VARARGS, NULL},
    {"gguf_read_raw_rows", f_gguf_read_raw_rows, METH_VARARGS, NULL},
    {"quantize_q4_k", f_quantize_q4_k, METH_VARARGS, NULL},
    {"tok_load", f_tok_load, METH_VARARGS, NULL},
    {"tok_info", f_tok_info, METH_VARARGS, NULL},
    {"tok_encode", f_tok_encode, METH_VARARGS, NULL},
    {"tok_decode", f_tok_decode, METH_VARARGS, NULL},
    {"tok_chat", f_tok_chat, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef vllmmodule = {
    PyModuleDef_HEAD_INIT,
    "_vllm",
    "EwokOS vLLM subset bridge: GGUF + tokenizer (projects/llm libs)",
    -1,
    module_methods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__vllm(void)
{
    return PyModule_Create(&vllmmodule);
}