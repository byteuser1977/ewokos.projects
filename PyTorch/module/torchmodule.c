/*
 * torchmodule.c - CPython extension `_torch` for the EwokOS PyTorch subset.
 *
 * Dlopen'd extension: built as _torch.<SOABI>.so into lib-dynload by the
 * python3.12 port's explicit torch-ext target, driven from projects/PyTorch's
 * Makefile.  Thin
 * binding over libtorch.a/libkuda.a; libc/libm/Py* references resolve against
 * the host export tables at load time.  Nested-list handling and the
 * nn/functional API live in the pure-Python torch package installed alongside.
 */
#include <Python.h>
#include "structmember.h"
#include <torch.h>
#include <string.h>

/* --- dtype / device objects --------------------------------------------- */

typedef struct {
    PyObject_HEAD
    torch_dtype dt;
} DtypeObject;

typedef struct {
    PyObject_HEAD
    torch_device dev;
} DeviceObject;

static PyObject *dtype_repr(PyObject *self)
{
    DtypeObject *d = (DtypeObject *)self;
    const char *s = "torch.float32";
    if (d->dt == TORCH_I64) s = "torch.int64";
    else if (d->dt == TORCH_Q4_K) s = "torch.q4_k";
    else if (d->dt == TORCH_Q6_K) s = "torch.q6_k";
    return PyUnicode_FromString(s);
}

static PyTypeObject DtypeType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "torch.dtype",
    .tp_basicsize = sizeof(DtypeObject),
    .tp_repr = dtype_repr,
    .tp_str = dtype_repr,
    .tp_flags = Py_TPFLAGS_DEFAULT,
};

static PyObject *device_repr(PyObject *self)
{
    DeviceObject *d = (DeviceObject *)self;
    return PyUnicode_FromFormat("device(type='%s')",
                                d->dev == TORCH_KUDA ? "kuda" : "cpu");
}

static PyTypeObject DeviceType;

static PyObject *device_richcompare(PyObject *a, PyObject *b, int op)
{
    if (!PyObject_TypeCheck(a, &DeviceType) ||
        !PyObject_TypeCheck(b, &DeviceType))
        Py_RETURN_NOTIMPLEMENTED;
    int eq = ((DeviceObject *)a)->dev == ((DeviceObject *)b)->dev;
    if (op == Py_EQ)
        return PyBool_FromLong(eq);
    if (op == Py_NE)
        return PyBool_FromLong(!eq);
    Py_RETURN_NOTIMPLEMENTED;
}

static PyTypeObject DeviceType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "torch.device",
    .tp_basicsize = sizeof(DeviceObject),
    .tp_repr = device_repr,
    .tp_str = device_repr,
    .tp_richcompare = device_richcompare,
    .tp_flags = Py_TPFLAGS_DEFAULT,
};

static DtypeObject dtype_f32 = {PyObject_HEAD_INIT(NULL) TORCH_F32};
static DtypeObject dtype_i64 = {PyObject_HEAD_INIT(NULL) TORCH_I64};
static DtypeObject dtype_q4_k = {PyObject_HEAD_INIT(NULL) TORCH_Q4_K};
static DtypeObject dtype_q6_k = {PyObject_HEAD_INIT(NULL) TORCH_Q6_K};
static DeviceObject device_cpu = {PyObject_HEAD_INIT(NULL) TORCH_CPU};
static DeviceObject device_kuda = {PyObject_HEAD_INIT(NULL) TORCH_KUDA};

static int parse_dtype(PyObject *o, torch_dtype *out)
{
    if (o == NULL || o == Py_None) {
        *out = TORCH_F32;
        return 0;
    }
    if (PyObject_TypeCheck(o, &DtypeType)) {
        *out = ((DtypeObject *)o)->dt;
        return 0;
    }
    if (PyUnicode_Check(o)) {
        const char *s = PyUnicode_AsUTF8(o);
        if (!strcmp(s, "float32") || !strcmp(s, "float")) {
            *out = TORCH_F32;
            return 0;
        }
        if (!strcmp(s, "int64") || !strcmp(s, "long")) {
            *out = TORCH_I64;
            return 0;
        }
        if (!strcmp(s, "q4_k")) {
            *out = TORCH_Q4_K;
            return 0;
        }
        if (!strcmp(s, "q6_k")) {
            *out = TORCH_Q6_K;
            return 0;
        }
    }
    PyErr_SetString(PyExc_TypeError,
                    "dtype must be torch.float32/int64/q4_k/q6_k");
    return -1;
}

static int parse_device(PyObject *o, torch_device *out)
{
    if (o == NULL || o == Py_None) {
        *out = TORCH_CPU;
        return 0;
    }
    if (PyObject_TypeCheck(o, &DeviceType)) {
        *out = ((DeviceObject *)o)->dev;
        return 0;
    }
    if (PyUnicode_Check(o)) {
        const char *s = PyUnicode_AsUTF8(o);
        if (!strcmp(s, "cpu")) {
            *out = TORCH_CPU;
            return 0;
        }
        if (!strcmp(s, "kuda") || !strcmp(s, "cuda")) {
            *out = TORCH_KUDA;
            return 0;
        }
    }
    PyErr_SetString(PyExc_TypeError, "device must be 'cpu', 'kuda' or 'cuda'");
    return -1;
}

static void raise_torch(void)
{
    PyErr_SetString(PyExc_RuntimeError, torch_last_error());
}

/* --- Tensor object ------------------------------------------------------- */

typedef struct {
    PyObject_HEAD
    torch_tensor *t;
    int requires_grad;
} TensorObject;

static PyTypeObject TensorType;

static PyObject *wrap(torch_tensor *t)
{
    if (!t) {
        raise_torch();
        return NULL;
    }
    TensorObject *o = PyObject_New(TensorObject, &TensorType);
    if (!o) {
        torch_tensor_release(t);
        return NULL;
    }
    o->t = t;
    o->requires_grad = 0;
    return (PyObject *)o;
}

static void tensor_dealloc(TensorObject *self)
{
    torch_tensor_release(self->t);
    PyObject_Free(self);
}

static int tensor_get_bool(TensorObject *self)
{
    if (torch_tensor_numel(self->t) != 1) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Boolean value of Tensor with more than one element "
                        "is ambiguous");
        return -1;
    }
    double v = torch_tensor_get(self->t, 0);
    return v != 0.0;
}

static PyObject *tensor_get_shape(TensorObject *self, void *closure);

static PyObject *tensor_repr(TensorObject *self)
{
    torch_tensor *c = torch_tensor_contiguous(self->t);
    if (!c)
        return NULL;
    int64_t n = torch_tensor_numel(c);
    PyObject *lst = PyList_New(0);
    if (!lst) {
        torch_tensor_release(c);
        return NULL;
    }
    for (int64_t i = 0; i < n && i < 64; i++) {
        double v = torch_tensor_get(c, i);
        PyObject *item = self->t->dtype == TORCH_I64
            ? PyLong_FromLongLong((long long)v)
            : PyFloat_FromDouble(v);
        if (!item || PyList_Append(lst, item) < 0) {
            Py_XDECREF(item);
            Py_DECREF(lst);
            torch_tensor_release(c);
            return NULL;
        }
        Py_DECREF(item);
    }
    PyObject *shp = tensor_get_shape(self, NULL);
    if (!shp) {
        Py_DECREF(lst);
        torch_tensor_release(c);
        return NULL;
    }
    PyObject *r = PyUnicode_FromFormat("tensor(%R, shape=%R, device='%s')",
                                       lst, shp,
                                       self->t->device == TORCH_KUDA ? "kuda"
                                                                     : "cpu");
    Py_DECREF(shp);
    Py_DECREF(lst);
    torch_tensor_release(c);
    return r;
}

/* shape/ndim/dtype/device getters */
static PyObject *tensor_get_shape(TensorObject *self, void *closure)
{
    PyObject *t = PyTuple_New(self->t->ndim);
    if (!t)
        return NULL;
    for (int i = 0; i < self->t->ndim; i++)
        PyTuple_SET_ITEM(t, i, PyLong_FromLongLong(self->t->shape[i]));
    return t;
}

static PyObject *tensor_get_ndim(TensorObject *self, void *closure)
{
    return PyLong_FromLong(self->t->ndim);
}

static PyObject *tensor_get_dtype(TensorObject *self, void *closure)
{
    DtypeObject *d = &dtype_f32;
    if (self->t->dtype == TORCH_I64) d = &dtype_i64;
    else if (self->t->dtype == TORCH_Q4_K) d = &dtype_q4_k;
    else if (self->t->dtype == TORCH_Q6_K) d = &dtype_q6_k;
    return Py_NewRef((PyObject *)d);
}

static PyObject *tensor_get_device(TensorObject *self, void *closure)
{
    DeviceObject *d = self->t->device == TORCH_KUDA ? &device_kuda
                                                    : &device_cpu;
    return Py_NewRef((PyObject *)d);
}

static PyObject *tensor_get_requires_grad(TensorObject *self, void *closure)
{
    return PyBool_FromLong(self->requires_grad);
}

static int tensor_set_requires_grad(TensorObject *self, PyObject *v,
                                    void *closure)
{
    int b = PyObject_IsTrue(v);
    if (b < 0)
        return -1;
    self->requires_grad = b;
    return 0;
}

static PyObject *tensor_get_grad(TensorObject *self, void *closure)
{
    Py_RETURN_NONE;
}

/* --- Tensor methods ------------------------------------------------------ */

static PyObject *m_numel(TensorObject *self, PyObject *unused)
{
    return PyLong_FromLongLong(torch_tensor_numel(self->t));
}

static PyObject *m_dim(TensorObject *self, PyObject *unused)
{
    return PyLong_FromLong(self->t->ndim);
}

static PyObject *m_item(TensorObject *self, PyObject *unused)
{
    if (torch_dtype_is_quant(self->t->dtype)) {
        PyErr_SetString(PyExc_RuntimeError,
                        "item(): quantized weights are opaque; dequantize()");
        return NULL;
    }
    if (torch_tensor_numel(self->t) != 1) {
        PyErr_SetString(PyExc_RuntimeError,
                        "only one element tensors can be converted to items");
        return NULL;
    }
    torch_tensor *c = torch_tensor_contiguous(self->t);
    if (!c)
        return NULL;
    double v = torch_tensor_get(c, 0);
    torch_tensor_release(c);
    if (self->t->dtype == TORCH_I64)
        return PyLong_FromLongLong((long long)v);
    return PyFloat_FromDouble(v);
}

static PyObject *m_flat(TensorObject *self, PyObject *unused)
{
    if (torch_dtype_is_quant(self->t->dtype)) {
        PyErr_SetString(PyExc_RuntimeError,
                        "quantized weights are opaque; dequantize() first");
        return NULL;
    }
    torch_tensor *c = torch_tensor_contiguous(self->t);
    if (!c)
        return NULL;
    int64_t n = torch_tensor_numel(c);
    PyObject *lst = PyList_New((Py_ssize_t)n);
    if (!lst) {
        torch_tensor_release(c);
        return NULL;
    }
    for (int64_t i = 0; i < n; i++) {
        double v = torch_tensor_get(c, i);
        PyObject *item = self->t->dtype == TORCH_I64
            ? PyLong_FromLongLong((long long)v)
            : PyFloat_FromDouble(v);
        if (!item) {
            Py_DECREF(lst);
            torch_tensor_release(c);
            return NULL;
        }
        PyList_SET_ITEM(lst, (Py_ssize_t)i, item);
    }
    torch_tensor_release(c);
    return lst;
}

static PyObject *nested_list(const torch_tensor *c, const int64_t *cstr,
                             int dim, int64_t base)
{
    if (dim == c->ndim) {
        double v = torch_tensor_get(c, base);
        return c->dtype == TORCH_I64 ? PyLong_FromLongLong((long long)v)
                                     : PyFloat_FromDouble(v);
    }
    int64_t n = c->shape[dim];
    PyObject *lst = PyList_New((Py_ssize_t)n);
    if (!lst)
        return NULL;
    for (int64_t i = 0; i < n; i++) {
        PyObject *item = nested_list(c, cstr, dim + 1, base + i * cstr[dim]);
        if (!item) {
            Py_DECREF(lst);
            return NULL;
        }
        PyList_SET_ITEM(lst, (Py_ssize_t)i, item);
    }
    return lst;
}

static PyObject *m_tolist(TensorObject *self, PyObject *unused)
{
    if (torch_dtype_is_quant(self->t->dtype)) {
        PyErr_SetString(PyExc_RuntimeError,
                        "tolist(): quantized weights are opaque; dequantize()");
        return NULL;
    }
    torch_tensor *c = torch_tensor_contiguous(self->t);
    if (!c)
        return NULL;
    int64_t cstr[TORCH_MAX_DIMS];
    int64_t acc = 1;
    for (int d = c->ndim - 1; d >= 0; d--) {
        cstr[d] = acc;
        acc *= c->shape[d];
    }
    PyObject *r = nested_list(c, cstr, 0, 0);
    torch_tensor_release(c);
    return r;
}

static PyObject *m_size(TensorObject *self, PyObject *args)
{
    int dim;
    if (!PyArg_ParseTuple(args, "|i", &dim))
        return NULL;
    if (PyTuple_GET_SIZE(args) == 0)
        return tensor_get_shape(self, NULL);
    if (dim < 0)
        dim += self->t->ndim;
    if (dim < 0 || dim >= self->t->ndim) {
        PyErr_SetString(PyExc_IndexError, "Dimension out of range");
        return NULL;
    }
    return PyLong_FromLongLong(self->t->shape[dim]);
}

static PyObject *m_bytes(TensorObject *self, PyObject *unused)
{
    torch_tensor *c = torch_tensor_contiguous(self->t);
    if (!c)
        return NULL;
    Py_ssize_t len;
    if (torch_dtype_is_quant(c->dtype))
        len = (Py_ssize_t)torch_quant_nbytes(c->dtype, torch_tensor_numel(c));
    else
        len = (Py_ssize_t)(torch_tensor_numel(c) * torch_dtype_size(c->dtype));
    PyObject *r = PyBytes_FromStringAndSize(torch_tensor_data(c), len);
    torch_tensor_release(c);
    return r;
}

static PyObject *m_clone(TensorObject *self, PyObject *unused)
{
    return wrap(torch_tensor_clone(self->t));
}

static PyObject *m_detach(TensorObject *self, PyObject *unused)
{
    /* shares storage; autograd is absent so detach is a plain alias */
    torch_tensor *t = self->t;
    return wrap(torch_tensor_view(t->dtype, t->device, t->ndim, t->shape,
                                  t->strides, t->offset, t->storage));
}

static PyObject *m_contiguous(TensorObject *self, PyObject *unused)
{
    return wrap(torch_tensor_contiguous(self->t));
}

static int parse_shape_args(PyObject *args, int64_t *shape, int *ndim)
{
    PyObject *seq = args;
    if (PyTuple_GET_SIZE(args) == 1) {
        PyObject *a = PyTuple_GET_ITEM(args, 0);
        if (PyTuple_Check(a) || PyList_Check(a))
            seq = a;
    }
    PyObject *fast = PySequence_Fast(seq, "shape must be a sequence of ints");
    if (!fast)
        return -1;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    if (n > TORCH_MAX_DIMS) {
        Py_DECREF(fast);
        PyErr_SetString(PyExc_ValueError, "too many dims");
        return -1;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        shape[i] = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(fast, i));
        if (shape[i] == -1 && PyErr_Occurred()) {
            Py_DECREF(fast);
            return -1;
        }
    }
    *ndim = (int)n;
    Py_DECREF(fast);
    return 0;
}

static PyObject *m_reshape(TensorObject *self, PyObject *args)
{
    int64_t shape[TORCH_MAX_DIMS];
    int nd;
    if (parse_shape_args(args, shape, &nd) < 0)
        return NULL;
    return wrap(torch_reshape(self->t, nd, shape));
}

static PyObject *m_transpose(TensorObject *self, PyObject *args)
{
    int d0, d1;
    if (!PyArg_ParseTuple(args, "ii", &d0, &d1))
        return NULL;
    return wrap(torch_transpose(self->t, d0, d1));
}

static PyObject *m_t(TensorObject *self, PyObject *unused)
{
    if (self->t->ndim != 2) {
        PyErr_SetString(PyExc_RuntimeError, "t() expects a 2-D tensor");
        return NULL;
    }
    return wrap(torch_transpose(self->t, 0, 1));
}

static PyObject *m_permute(TensorObject *self, PyObject *args)
{
    int dims[TORCH_MAX_DIMS];
    int64_t tmp[TORCH_MAX_DIMS];
    int nd;
    if (parse_shape_args(args, tmp, &nd) < 0)
        return NULL;
    if (nd != self->t->ndim) {
        PyErr_SetString(PyExc_ValueError, "permute: wrong number of dims");
        return NULL;
    }
    for (int i = 0; i < nd; i++)
        dims[i] = (int)tmp[i];
    return wrap(torch_permute(self->t, dims));
}

static PyObject *m_flatten(TensorObject *self, PyObject *args)
{
    int start = 0, end = -1;
    if (!PyArg_ParseTuple(args, "|ii", &start, &end))
        return NULL;
    return wrap(torch_flatten(self->t, start, end));
}

static PyObject *m_select(TensorObject *self, PyObject *args)
{
    int dim;
    long long index;
    if (!PyArg_ParseTuple(args, "iL", &dim, &index))
        return NULL;
    return wrap(torch_select(self->t, dim, index));
}

static PyObject *m_to(TensorObject *self, PyObject *args, PyObject *kw)
{
    PyObject *arg = NULL, *dto = NULL, *devo = NULL;
    static char *kwlist[] = {"arg", "dtype", "device", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kw, "|OOO", kwlist,
                                     &arg, &dto, &devo))
        return NULL;
    if (arg) {
        if (PyObject_TypeCheck(arg, &DtypeType))
            dto = arg;
        else if (PyObject_TypeCheck(arg, &DeviceType))
            devo = arg;
        else if (PyUnicode_Check(arg)) {
            const char *s = PyUnicode_AsUTF8(arg);
            if (s && (!strcmp(s, "float32") || !strcmp(s, "float") ||
                      !strcmp(s, "int64") || !strcmp(s, "long") ||
                      !strcmp(s, "q4_k") || !strcmp(s, "q6_k")))
                dto = arg;
            else
                devo = arg;
        } else {
            PyErr_SetString(PyExc_TypeError, "to(): bad argument");
            return NULL;
        }
    }
    torch_device dev = self->t->device;
    if (devo && parse_device(devo, &dev) < 0)
        return NULL;
    if (dto) {
        torch_dtype dt;
        if (parse_dtype(dto, &dt) < 0)
            return NULL;
        if (dt == TORCH_F32) {
            if (torch_dtype_is_quant(self->t->dtype))
                return wrap(torch_dequantize(self->t, dev));
            return wrap(torch_tensor_to(self->t, dev));
        }
        if (dt == self->t->dtype)
            return wrap(torch_tensor_to(self->t, dev));
        PyErr_SetString(PyExc_RuntimeError,
                        "to(): only float32 expansion is supported");
        return NULL;
    }
    return wrap(torch_tensor_to(self->t, dev));
}

static PyObject *m_dequantize(TensorObject *self, PyObject *unused)
{
    return wrap(torch_dequantize(self->t, self->t->device));
}

static PyObject *m_cpu(TensorObject *self, PyObject *unused)
{
    return wrap(torch_tensor_to(self->t, TORCH_CPU));
}

static PyObject *m_cuda(TensorObject *self, PyObject *unused)
{
    return wrap(torch_tensor_to(self->t, TORCH_KUDA));
}

static PyObject *m_fill_(TensorObject *self, PyObject *args)
{
    double v;
    if (!PyArg_ParseTuple(args, "d", &v))
        return NULL;
    if (torch_fill_(self->t, v) != 0) {
        raise_torch();
        return NULL;
    }
    return Py_NewRef((PyObject *)self);
}

static PyObject *m_zero_(TensorObject *self, PyObject *unused)
{
    if (torch_zero_(self->t) != 0) {
        raise_torch();
        return NULL;
    }
    return Py_NewRef((PyObject *)self);
}

static PyObject *m_copy_(TensorObject *self, PyObject *args)
{
    PyObject *src;
    if (!PyArg_ParseTuple(args, "O!", &TensorType, &src))
        return NULL;
    if (torch_copy_(self->t, ((TensorObject *)src)->t) != 0) {
        raise_torch();
        return NULL;
    }
    return Py_NewRef((PyObject *)self);
}

static PyObject *reduce_method(TensorObject *self, PyObject *args,
                               PyObject *kwargs, int op)
{
    static char *kwlist[] = {"dim", "keepdim", NULL};
    PyObject *dimo = Py_None;
    int keepdim = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|Op", kwlist,
                                     &dimo, &keepdim))
        return NULL;
    int dim = -1;
    if (dimo != Py_None) {
        dim = (int)PyLong_AsLong(dimo);
        if (dim == -1 && PyErr_Occurred())
            return NULL;
    }
    torch_tensor *r = NULL;
    switch (op) {
    case 0: r = torch_sum(self->t, dim, keepdim); break;
    case 1: r = torch_mean(self->t, dim, keepdim); break;
    case 2: r = torch_max(self->t, dim, keepdim); break;
    case 3: r = torch_min(self->t, dim, keepdim); break;
    case 4: r = torch_argmax(self->t, dim, keepdim); break;
    }
    return wrap(r);
}

static PyObject *m_sum(TensorObject *self, PyObject *args, PyObject *kw)
{
    return reduce_method(self, args, kw, 0);
}

static PyObject *m_mean(TensorObject *self, PyObject *args, PyObject *kw)
{
    return reduce_method(self, args, kw, 1);
}

static PyObject *m_max(TensorObject *self, PyObject *args, PyObject *kw)
{
    return reduce_method(self, args, kw, 2);
}

static PyObject *m_min(TensorObject *self, PyObject *args, PyObject *kw)
{
    return reduce_method(self, args, kw, 3);
}

static PyObject *m_argmax(TensorObject *self, PyObject *args, PyObject *kw)
{
    return reduce_method(self, args, kw, 4);
}

static PyObject *m_softmax(TensorObject *self, PyObject *args)
{
    int dim = -1;
    if (!PyArg_ParseTuple(args, "|i", &dim))
        return NULL;
    return wrap(torch_softmax(self->t, dim));
}

#define UNARY_METHOD(name, fn) \
    static PyObject *name(TensorObject *self, PyObject *unused) \
    { \
        return wrap(fn(self->t)); \
    }

UNARY_METHOD(m_exp, torch_exp)
UNARY_METHOD(m_log, torch_log)
UNARY_METHOD(m_sqrt, torch_sqrt)
UNARY_METHOD(m_tanh, torch_tanh)
UNARY_METHOD(m_sigmoid, torch_sigmoid)
UNARY_METHOD(m_relu, torch_relu)
UNARY_METHOD(m_gelu, torch_gelu)
UNARY_METHOD(m_silu, torch_silu)
UNARY_METHOD(m_abs, torch_abs)
UNARY_METHOD(m_neg, torch_neg)

static PyObject *m_backward(TensorObject *self, PyObject *args)
{
    (void)self;
    (void)args;
    PyErr_SetString(PyExc_RuntimeError,
                    "autograd is not supported in the EwokOS torch subset "
                    "(inference only)");
    return NULL;
}

static PyMethodDef tensor_methods[] = {
    {"numel", (PyCFunction)m_numel, METH_NOARGS, NULL},
    {"dim", (PyCFunction)m_dim, METH_NOARGS, NULL},
    {"item", (PyCFunction)m_item, METH_NOARGS, NULL},
    {"_flat", (PyCFunction)m_flat, METH_NOARGS, NULL},
    {"tolist", (PyCFunction)m_tolist, METH_NOARGS, NULL},
    {"size", (PyCFunction)m_size, METH_VARARGS, NULL},
    {"_bytes", (PyCFunction)m_bytes, METH_NOARGS, NULL},
    {"clone", (PyCFunction)m_clone, METH_NOARGS, NULL},
    {"detach", (PyCFunction)m_detach, METH_NOARGS, NULL},
    {"contiguous", (PyCFunction)m_contiguous, METH_NOARGS, NULL},
    {"reshape", (PyCFunction)m_reshape, METH_VARARGS, NULL},
    {"view", (PyCFunction)m_reshape, METH_VARARGS, NULL},
    {"transpose", (PyCFunction)m_transpose, METH_VARARGS, NULL},
    {"t", (PyCFunction)m_t, METH_NOARGS, NULL},
    {"permute", (PyCFunction)m_permute, METH_VARARGS, NULL},
    {"flatten", (PyCFunction)m_flatten, METH_VARARGS, NULL},
    {"select", (PyCFunction)m_select, METH_VARARGS, NULL},
    {"to", _PyCFunction_CAST(m_to), METH_VARARGS | METH_KEYWORDS, NULL},
    {"dequantize", (PyCFunction)m_dequantize, METH_NOARGS, NULL},
    {"cpu", (PyCFunction)m_cpu, METH_NOARGS, NULL},
    {"cuda", (PyCFunction)m_cuda, METH_NOARGS, NULL},
    {"fill_", (PyCFunction)m_fill_, METH_VARARGS, NULL},
    {"zero_", (PyCFunction)m_zero_, METH_NOARGS, NULL},
    {"copy_", (PyCFunction)m_copy_, METH_VARARGS, NULL},
    {"sum", _PyCFunction_CAST(m_sum), METH_VARARGS | METH_KEYWORDS, NULL},
    {"mean", _PyCFunction_CAST(m_mean), METH_VARARGS | METH_KEYWORDS, NULL},
    {"max", _PyCFunction_CAST(m_max), METH_VARARGS | METH_KEYWORDS, NULL},
    {"min", _PyCFunction_CAST(m_min), METH_VARARGS | METH_KEYWORDS, NULL},
    {"argmax", _PyCFunction_CAST(m_argmax), METH_VARARGS | METH_KEYWORDS, NULL},
    {"softmax", (PyCFunction)m_softmax, METH_VARARGS, NULL},
    {"exp", (PyCFunction)m_exp, METH_NOARGS, NULL},
    {"log", (PyCFunction)m_log, METH_NOARGS, NULL},
    {"sqrt", (PyCFunction)m_sqrt, METH_NOARGS, NULL},
    {"tanh", (PyCFunction)m_tanh, METH_NOARGS, NULL},
    {"sigmoid", (PyCFunction)m_sigmoid, METH_NOARGS, NULL},
    {"relu", (PyCFunction)m_relu, METH_NOARGS, NULL},
    {"gelu", (PyCFunction)m_gelu, METH_NOARGS, NULL},
    {"silu", (PyCFunction)m_silu, METH_NOARGS, NULL},
    {"abs", (PyCFunction)m_abs, METH_NOARGS, NULL},
    {"neg", (PyCFunction)m_neg, METH_NOARGS, NULL},
    {"backward", (PyCFunction)m_backward, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef tensor_getset[] = {
    {"shape", (getter)tensor_get_shape, NULL, NULL, NULL},
    {"ndim", (getter)tensor_get_ndim, NULL, NULL, NULL},
    {"dtype", (getter)tensor_get_dtype, NULL, NULL, NULL},
    {"device", (getter)tensor_get_device, NULL, NULL, NULL},
    {"requires_grad", (getter)tensor_get_requires_grad,
     (setter)tensor_set_requires_grad, NULL, NULL},
    {"grad", (getter)tensor_get_grad, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

/* --- operators / indexing ------------------------------------------------ */

static torch_tensor *coerce_number(PyObject *o, torch_device dev,
                                   torch_dtype dt)
{
    double v;
    if (PyLong_Check(o)) {
        v = (double)PyLong_AsLongLong(o);
    } else if (PyFloat_Check(o)) {
        v = PyFloat_AsDouble(o);
        dt = TORCH_F32; /* float scalar promotes an int64 operand */
    } else {
        PyErr_SetString(PyExc_TypeError, "operand must be a Tensor or number");
        return NULL;
    }
    if (PyErr_Occurred())
        return NULL;
    return torch_scalar(dt, dev, v);
}

static PyObject *binary_op(PyObject *a, PyObject *b, int op)
{
    int a_is_t = PyObject_TypeCheck(a, &TensorType);
    int b_is_t = PyObject_TypeCheck(b, &TensorType);
    if (!a_is_t && !b_is_t)
        Py_RETURN_NOTIMPLEMENTED;
    TensorObject *ref = a_is_t ? (TensorObject *)a : (TensorObject *)b;
    torch_tensor *x = a_is_t ? ((TensorObject *)a)->t : NULL;
    torch_tensor *y = b_is_t ? ((TensorObject *)b)->t : NULL;
    int x_owned = 0, y_owned = 0;
    if (!x) {
        x = coerce_number(a, ref->t->device, ref->t->dtype);
        x_owned = 1;
    }
    if (!y) {
        y = coerce_number(b, ref->t->device, ref->t->dtype);
        y_owned = 1;
    }
    if (!x || !y) {
        if (x_owned)
            torch_tensor_release(x);
        if (y_owned)
            torch_tensor_release(y);
        return NULL;
    }
    torch_tensor *r = NULL;
    switch (op) {
    case 0: r = torch_add(x, y); break;
    case 1: r = torch_sub(x, y); break;
    case 2: r = torch_mul(x, y); break;
    case 3: r = torch_div(x, y); break;
    case 4: r = torch_eq(x, y); break;
    case 5: r = torch_ne(x, y); break;
    case 6: r = torch_lt(x, y); break;
    case 7: r = torch_le(x, y); break;
    case 8: r = torch_gt(x, y); break;
    case 9: r = torch_ge(x, y); break;
    case 10: r = torch_matmul(x, y); break;
    }
    if (x_owned)
        torch_tensor_release(x);
    if (y_owned)
        torch_tensor_release(y);
    return wrap(r);
}

static PyObject *nb_add(PyObject *a, PyObject *b) { return binary_op(a, b, 0); }
static PyObject *nb_sub(PyObject *a, PyObject *b) { return binary_op(a, b, 1); }
static PyObject *nb_mul(PyObject *a, PyObject *b) { return binary_op(a, b, 2); }
static PyObject *nb_div(PyObject *a, PyObject *b) { return binary_op(a, b, 3); }
static PyObject *nb_mm(PyObject *a, PyObject *b) { return binary_op(a, b, 10); }

static PyObject *nb_neg(PyObject *a)
{
    return wrap(torch_neg(((TensorObject *)a)->t));
}

static PyObject *nb_abs(PyObject *a)
{
    return wrap(torch_abs(((TensorObject *)a)->t));
}

static PyNumberMethods tensor_as_number = {
    .nb_add = nb_add,
    .nb_subtract = nb_sub,
    .nb_multiply = nb_mul,
    .nb_true_divide = nb_div,
    .nb_negative = nb_neg,
    .nb_absolute = nb_abs,
    .nb_bool = (inquiry)tensor_get_bool,
    .nb_matrix_multiply = nb_mm,
};

static PyObject *tensor_richcompare(PyObject *a, PyObject *b, int op)
{
    switch (op) {
    case Py_EQ: return binary_op(a, b, 4);
    case Py_NE: return binary_op(a, b, 5);
    case Py_LT: return binary_op(a, b, 6);
    case Py_LE: return binary_op(a, b, 7);
    case Py_GT: return binary_op(a, b, 8);
    case Py_GE: return binary_op(a, b, 9);
    }
    Py_RETURN_NOTIMPLEMENTED;
}

static Py_ssize_t tensor_length(TensorObject *self)
{
    if (self->t->ndim == 0) {
        PyErr_SetString(PyExc_TypeError, "len() of a 0-d tensor");
        return -1;
    }
    return (Py_ssize_t)self->t->shape[0];
}

static PyObject *tensor_subscript(TensorObject *self, PyObject *key)
{
    if (PyLong_Check(key)) {
        int64_t idx = PyLong_AsLongLong(key);
        if (idx == -1 && PyErr_Occurred())
            return NULL;
        if (self->t->ndim == 0) {
            PyErr_SetString(PyExc_IndexError, "too many indices");
            return NULL;
        }
        int64_t n = self->t->shape[0];
        int64_t i = idx < 0 ? idx + n : idx;
        if (i < 0 || i >= n) {
            PyErr_SetString(PyExc_IndexError, "index out of range");
            return NULL;
        }
        return wrap(torch_select(self->t, 0, idx));
    }
    if (PySlice_Check(key)) {
        Py_ssize_t start, stop, step;
        if (self->t->ndim == 0) {
            PyErr_SetString(PyExc_IndexError, "too many indices");
            return NULL;
        }
        if (PySlice_Unpack(key, &start, &stop, &step) < 0)
            return NULL;
        if (step <= 0) {
            PyErr_SetString(PyExc_ValueError, "slice step must be positive");
            return NULL;
        }
        Py_ssize_t len = self->t->shape[0];
        if (start < 0)
            start += len;
        if (stop < 0)
            stop += len;
        if (start < 0)
            start = 0;
        if (stop > len)
            stop = len;
        if (stop < start)
            stop = start;
        return wrap(torch_slice(self->t, 0, start, stop, step));
    }
    if (PyTuple_Check(key)) {
        torch_tensor *cur = self->t;
        torch_tensor_retain(cur);
        Py_ssize_t n = PyTuple_GET_SIZE(key);
        /* int keys drop a dim (select); slices keep it, so track which
         * dim the next key applies to. */
        int dim = 0;
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject *k = PyTuple_GET_ITEM(key, i);
            torch_tensor *next = NULL;
            if (PyLong_Check(k)) {
                int64_t idx = PyLong_AsLongLong(k);
                if (idx == -1 && PyErr_Occurred()) {
                    torch_tensor_release(cur);
                    return NULL;
                }
                next = torch_select(cur, dim, idx);
            } else if (PySlice_Check(k)) {
                Py_ssize_t start, stop, step;
                if (PySlice_Unpack(k, &start, &stop, &step) < 0 ||
                    step <= 0) {
                    torch_tensor_release(cur);
                    if (!PyErr_Occurred())
                        PyErr_SetString(PyExc_ValueError,
                                        "slice step must be positive");
                    return NULL;
                }
                int64_t len = dim < cur->ndim ? cur->shape[dim] : 0;
                if (start < 0)
                    start += len;
                if (stop < 0)
                    stop += len;
                if (start < 0)
                    start = 0;
                if (stop > len)
                    stop = len;
                if (stop < start)
                    stop = start;
                next = torch_slice(cur, dim, start, stop, step);
                dim++;
            } else {
                torch_tensor_release(cur);
                PyErr_SetString(PyExc_TypeError,
                                "index must be int or slice");
                return NULL;
            }
            torch_tensor_release(cur);
            if (!next) {
                raise_torch();
                return NULL;
            }
            cur = next;
        }
        return wrap(cur);
    }
    PyErr_SetString(PyExc_TypeError, "index must be int, slice or tuple");
    return NULL;
}

static PyMappingMethods tensor_as_mapping = {
    .mp_length = (lenfunc)tensor_length,
    .mp_subscript = (binaryfunc)tensor_subscript,
};

static PyTypeObject TensorType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "torch.Tensor",
    .tp_basicsize = sizeof(TensorObject),
    .tp_dealloc = (destructor)tensor_dealloc,
    .tp_repr = (reprfunc)tensor_repr,
    .tp_as_number = &tensor_as_number,
    .tp_as_mapping = &tensor_as_mapping,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_richcompare = tensor_richcompare,
    .tp_methods = tensor_methods,
    .tp_getset = tensor_getset,
};/* --- module-level factories and ops -------------------------------------- */

static PyObject *f_from_flat(PyObject *self, PyObject *args)
{
    PyObject *seq, *shapeo, *dto = Py_None, *devo = Py_None;
    if (!PyArg_ParseTuple(args, "OO|OO", &seq, &shapeo, &dto, &devo))
        return NULL;
    torch_dtype dt;
    torch_device dev;
    if (parse_dtype(dto, &dt) < 0 || parse_device(devo, &dev) < 0)
        return NULL;
    int64_t shape[TORCH_MAX_DIMS];
    int nd;
    PyObject *shargs = PyTuple_Pack(1, shapeo);
    if (!shargs)
        return NULL;
    int rc = parse_shape_args(shargs, shape, &nd);
    Py_DECREF(shargs);
    if (rc < 0)
        return NULL;
    PyObject *fast = PySequence_Fast(seq, "data must be a sequence");
    if (!fast)
        return NULL;
    torch_tensor *t = torch_tensor_new(dt, dev, nd, shape);
    if (!t) {
        Py_DECREF(fast);
        raise_torch();
        return NULL;
    }
    int64_t n = torch_tensor_numel(t);
    if (PySequence_Fast_GET_SIZE(fast) != n) {
        Py_DECREF(fast);
        torch_tensor_release(t);
        PyErr_SetString(PyExc_ValueError, "data length does not match shape");
        return NULL;
    }
    for (int64_t i = 0; i < n; i++) {
        PyObject *item = PySequence_Fast_GET_ITEM(fast, i);
        double v = PyFloat_AsDouble(item);
        if (v == -1.0 && PyErr_Occurred()) {
            Py_DECREF(fast);
            torch_tensor_release(t);
            return NULL;
        }
        if (dt == TORCH_I64)
            ((int64_t *)torch_tensor_data(t))[i] = (int64_t)v;
        else
            ((float *)torch_tensor_data(t))[i] = (float)v;
    }
    Py_DECREF(fast);
    return wrap(t);
}

static PyObject *factory(PyObject *args, PyObject *kwargs, int kind)
{
    static char *kwlist[] = {"size", "dtype", "device", "fill_value", NULL};
    PyObject *shapeo, *dto = Py_None, *devo = Py_None;
    double fill = 0.0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|OOd", kwlist,
                                     &shapeo, &dto, &devo, &fill))
        return NULL;
    torch_dtype dt;
    torch_device dev;
    if (parse_dtype(dto, &dt) < 0 || parse_device(devo, &dev) < 0)
        return NULL;
    int64_t shape[TORCH_MAX_DIMS];
    int nd;
    PyObject *shargs = PyTuple_Pack(1, shapeo);
    if (!shargs)
        return NULL;
    int rc = parse_shape_args(shargs, shape, &nd);
    Py_DECREF(shargs);
    if (rc < 0)
        return NULL;
    if (kind == 1)
        fill = 1.0;
    /* empty() is zero-filled in this subset (documented) */
    return wrap(torch_full(dt, dev, nd, shape, fill));
}

static PyObject *f_zeros(PyObject *self, PyObject *args, PyObject *kw)
{
    return factory(args, kw, 0);
}

static PyObject *f_ones(PyObject *self, PyObject *args, PyObject *kw)
{
    return factory(args, kw, 1);
}

static PyObject *f_empty(PyObject *self, PyObject *args, PyObject *kw)
{
    return factory(args, kw, 0);
}

static PyObject *f_full(PyObject *self, PyObject *args, PyObject *kw)
{
    return factory(args, kw, 2);
}

static PyObject *f_scalar(PyObject *self, PyObject *args)
{
    double v;
    PyObject *dto = Py_None, *devo = Py_None;
    if (!PyArg_ParseTuple(args, "d|OO", &v, &dto, &devo))
        return NULL;
    torch_dtype dt;
    torch_device dev;
    if (parse_dtype(dto, &dt) < 0 || parse_device(devo, &dev) < 0)
        return NULL;
    return wrap(torch_scalar(dt, dev, v));
}

static PyObject *f_arange(PyObject *self, PyObject *args)
{
    /* arange(end) | arange(end, device) | arange(start, end[, step[, device]]) */
    Py_ssize_t n = PyTuple_GET_SIZE(args);
    if (n < 1 || n > 4) {
        PyErr_SetString(PyExc_TypeError, "arange expects 1 to 4 arguments");
        return NULL;
    }
    double start = PyFloat_AsDouble(PyTuple_GET_ITEM(args, 0));
    if (start == -1.0 && PyErr_Occurred())
        return NULL;
    double end = 0.0, step = 1.0;
    PyObject *devo = Py_None;
    int have_end = 0;
    if (n >= 2) {
        PyObject *a1 = PyTuple_GET_ITEM(args, 1);
        if (PyFloat_Check(a1) || PyLong_Check(a1)) {
            end = PyFloat_AsDouble(a1);
            have_end = 1;
        } else {
            /* second arg was device */
            devo = a1;
        }
    }
    if (have_end && n >= 3) {
        step = PyFloat_AsDouble(PyTuple_GET_ITEM(args, 2));
        if (step == -1.0 && PyErr_Occurred())
            return NULL;
    }
    if (have_end && n >= 4)
        devo = PyTuple_GET_ITEM(args, 3);
    if (!have_end) {
        end = start;
        start = 0.0;
    }
    torch_device dev;
    if (parse_device(devo, &dev) < 0)
        return NULL;
    return wrap(torch_arange(dev, start, end, step));
}

static PyObject *f_randn(PyObject *self, PyObject *args)
{
    PyObject *shapeo, *devo = Py_None;
    if (!PyArg_ParseTuple(args, "O|O", &shapeo, &devo))
        return NULL;
    torch_device dev;
    if (parse_device(devo, &dev) < 0)
        return NULL;
    int64_t shape[TORCH_MAX_DIMS];
    int nd;
    PyObject *shargs = PyTuple_Pack(1, shapeo);
    if (!shargs)
        return NULL;
    int rc = parse_shape_args(shargs, shape, &nd);
    Py_DECREF(shargs);
    if (rc < 0)
        return NULL;
    return wrap(torch_randn(dev, nd, shape));
}

static PyObject *f_manual_seed(PyObject *self, PyObject *args)
{
    unsigned long long seed;
    if (!PyArg_ParseTuple(args, "K", &seed))
        return NULL;
    torch_manual_seed(seed);
    Py_RETURN_NONE;
}

static void buffer_release(void *owner)
{
    Py_buffer *buf = owner;
    PyBuffer_Release(buf);
    PyMem_Free(buf);
}

static PyObject *f_frombuffer(PyObject *self, PyObject *args, PyObject *kw)
{
    static char *kwlist[] = {"buffer", "dtype", "device", NULL};
    PyObject *obj, *dto = Py_None, *devo = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O|OO", kwlist,
                                     &obj, &dto, &devo))
        return NULL;
    torch_dtype dt;
    torch_device dev;
    if (parse_dtype(dto, &dt) < 0 || parse_device(devo, &dev) < 0)
        return NULL;
    Py_buffer *buf = PyMem_Malloc(sizeof(Py_buffer));
    if (!buf)
        return PyErr_NoMemory();
    if (PyObject_GetBuffer(obj, buf, PyBUF_SIMPLE) < 0) {
        PyMem_Free(buf);
        return NULL;
    }
    size_t es = torch_dtype_size(dt);
    int64_t n;
    if (torch_dtype_is_quant(dt)) {
        size_t blk = dt == TORCH_Q4_K ? 144 : 210;
        n = (int64_t)(buf->len / (Py_ssize_t)blk) * 256;
    } else {
        n = buf->len / (Py_ssize_t)es;
    }
    torch_tensor *t = torch_from_blob(dt, dev, 1, &n, buf->buf,
                                      (size_t)buf->len, buffer_release, buf);
    if (!t) {
        PyBuffer_Release(buf);
        PyMem_Free(buf);
        raise_torch();
        return NULL;
    }
    return wrap(t);
}

static PyObject *f_cat(PyObject *self, PyObject *args)
{
    PyObject *seq;
    int dim = 0;
    if (!PyArg_ParseTuple(args, "O|i", &seq, &dim))
        return NULL;
    PyObject *fast = PySequence_Fast(seq, "cat expects a sequence");
    if (!fast)
        return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    if (n == 0) {
        Py_DECREF(fast);
        PyErr_SetString(PyExc_ValueError, "cat: empty sequence");
        return NULL;
    }
    torch_tensor **ts = PyMem_Malloc((size_t)n * sizeof(torch_tensor *));
    if (!ts) {
        Py_DECREF(fast);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *item = PySequence_Fast_GET_ITEM(fast, i);
        if (!PyObject_TypeCheck(item, &TensorType)) {
            PyMem_Free(ts);
            Py_DECREF(fast);
            PyErr_SetString(PyExc_TypeError, "cat: expected Tensors");
            return NULL;
        }
        ts[i] = ((TensorObject *)item)->t;
    }
    torch_tensor *r = torch_cat(ts, (int)n, dim);
    PyMem_Free(ts);
    Py_DECREF(fast);
    return wrap(r);
}

static PyObject *f_matmul(PyObject *self, PyObject *args)
{
    PyObject *a, *b;
    if (!PyArg_ParseTuple(args, "O!O!", &TensorType, &a, &TensorType, &b))
        return NULL;
    return wrap(torch_matmul(((TensorObject *)a)->t, ((TensorObject *)b)->t));
}

static PyObject *f_dot(PyObject *self, PyObject *args)
{
    PyObject *a, *b;
    if (!PyArg_ParseTuple(args, "O!O!", &TensorType, &a, &TensorType, &b))
        return NULL;
    return wrap(torch_dot(((TensorObject *)a)->t, ((TensorObject *)b)->t));
}

static PyObject *f_linear(PyObject *self, PyObject *args)
{
    PyObject *x, *w, *b = Py_None;
    if (!PyArg_ParseTuple(args, "O!O!|O", &TensorType, &x, &TensorType, &w, &b))
        return NULL;
    torch_tensor *bias = NULL;
    if (b != Py_None) {
        if (!PyObject_TypeCheck(b, &TensorType)) {
            PyErr_SetString(PyExc_TypeError, "bias must be a Tensor or None");
            return NULL;
        }
        bias = ((TensorObject *)b)->t;
    }
    return wrap(torch_linear(((TensorObject *)x)->t, ((TensorObject *)w)->t,
                             bias));
}

static PyObject *f_softmax(PyObject *self, PyObject *args)
{
    PyObject *x;
    int dim = -1;
    if (!PyArg_ParseTuple(args, "O!|i", &TensorType, &x, &dim))
        return NULL;
    return wrap(torch_softmax(((TensorObject *)x)->t, dim));
}

static PyObject *f_layer_norm(PyObject *self, PyObject *args)
{
    PyObject *x, *nshape, *w = Py_None, *b = Py_None;
    double eps = 1e-5;
    if (!PyArg_ParseTuple(args, "O!O|OOd", &TensorType, &x, &nshape,
                          &w, &b, &eps))
        return NULL;
    int64_t cols = 1;
    if (PyLong_Check(nshape)) {
        cols = PyLong_AsLongLong(nshape);
    } else {
        PyObject *fast = PySequence_Fast(nshape, "normalized_shape");
        if (!fast)
            return NULL;
        for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(fast); i++)
            cols *= PyLong_AsLongLong(PySequence_Fast_GET_ITEM(fast, i));
        Py_DECREF(fast);
    }
    if (cols == -1 && PyErr_Occurred())
        return NULL;
    torch_tensor *wt = NULL, *bt = NULL;
    if (w != Py_None) {
        if (!PyObject_TypeCheck(w, &TensorType)) {
            PyErr_SetString(PyExc_TypeError, "weight must be a Tensor");
            return NULL;
        }
        wt = ((TensorObject *)w)->t;
    }
    if (b != Py_None) {
        if (!PyObject_TypeCheck(b, &TensorType)) {
            PyErr_SetString(PyExc_TypeError, "bias must be a Tensor");
            return NULL;
        }
        bt = ((TensorObject *)b)->t;
    }
    return wrap(torch_layer_norm(((TensorObject *)x)->t, cols, wt, bt, eps));
}

static PyObject *f_rms_norm(PyObject *self, PyObject *args)
{
    PyObject *x, *w;
    double eps = 1e-5;
    if (!PyArg_ParseTuple(args, "O!O!|d", &TensorType, &x, &TensorType, &w,
                          &eps))
        return NULL;
    return wrap(torch_rms_norm(((TensorObject *)x)->t, ((TensorObject *)w)->t,
                               eps));
}

#define MODULE_BINARY(name, op) \
    static PyObject *name(PyObject *self, PyObject *args) \
    { \
        PyObject *a, *b; \
        if (!PyArg_ParseTuple(args, "OO", &a, &b)) \
            return NULL; \
        return binary_op(a, b, op); \
    }

MODULE_BINARY(f_add, 0)
MODULE_BINARY(f_sub, 1)
MODULE_BINARY(f_mul, 2)
MODULE_BINARY(f_div, 3)
MODULE_BINARY(f_eq, 4)
MODULE_BINARY(f_ne, 5)
MODULE_BINARY(f_lt, 6)
MODULE_BINARY(f_le, 7)
MODULE_BINARY(f_gt, 8)
MODULE_BINARY(f_ge, 9)

static PyObject *f_is_tensor(PyObject *self, PyObject *args)
{
    PyObject *o;
    if (!PyArg_ParseTuple(args, "O", &o))
        return NULL;
    return PyBool_FromLong(PyObject_TypeCheck(o, &TensorType));
}

static PyObject *f_device(PyObject *self, PyObject *args)
{
    PyObject *o;
    if (!PyArg_ParseTuple(args, "O", &o))
        return NULL;
    torch_device dev;
    if (parse_device(o, &dev) < 0)
        return NULL;
    DeviceObject *d = dev == TORCH_KUDA ? &device_kuda : &device_cpu;
    return Py_NewRef((PyObject *)d);
}

static PyObject *f_kuda_available(PyObject *self, PyObject *unused)
{
    return PyBool_FromLong(torch_kuda_available());
}

static PyObject *f_kuda_device_name(PyObject *self, PyObject *unused)
{
    if (!torch_kuda_available())
        return PyUnicode_FromString("");
    return PyUnicode_FromString(torch_kuda_device_name());
}

static PyObject *f_set_num_threads(PyObject *self, PyObject *args)
{
    int n;
    if (!PyArg_ParseTuple(args, "i", &n))
        return NULL;
    /* single-threaded by contract; accept and ignore */
    Py_RETURN_NONE;
}

static PyObject *f_get_num_threads(PyObject *self, PyObject *unused)
{
    return PyLong_FromLong(1);
}

/* --- device-resident weight plumbing (large-model load path) ------------- */

static PyObject *f_kuda_alloc(PyObject *self, PyObject *args)
{
    unsigned long long bytes;
    if (!PyArg_ParseTuple(args, "K", &bytes))
        return NULL;
    torch_dptr d = 0;
    if (torch_kuda_alloc((size_t)bytes, &d) != 0) {
        raise_torch();
        return NULL;
    }
    return PyLong_FromUnsignedLongLong(d);
}

static PyObject *f_kuda_upload_at(PyObject *self, PyObject *args)
{
    unsigned long long d, off;
    PyObject *obj;
    if (!PyArg_ParseTuple(args, "KKO", &d, &off, &obj))
        return NULL;
    Py_buffer buf;
    if (PyObject_GetBuffer(obj, &buf, PyBUF_SIMPLE) < 0)
        return NULL;
    int rc = torch_kuda_upload_at((torch_dptr)d, (size_t)off,
                                  buf.buf, (size_t)buf.len);
    PyBuffer_Release(&buf);
    if (rc != 0) {
        raise_torch();
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *f_kuda_free(PyObject *self, PyObject *args)
{
    unsigned long long d;
    if (!PyArg_ParseTuple(args, "K", &d))
        return NULL;
    torch_kuda_release((torch_dptr)d);
    Py_RETURN_NONE;
}

static PyObject *f_kuda_memset(PyObject *self, PyObject *args)
{
    unsigned long long d, v, bytes;
    if (!PyArg_ParseTuple(args, "KKK", &d, &v, &bytes))
        return NULL;
    if (v > 255) {
        PyErr_SetString(PyExc_ValueError, "memset value must be 0..255");
        return NULL;
    }
    if (torch_kuda_memset((torch_dptr)d, (unsigned char)v,
                          (size_t)bytes) != 0) {
        raise_torch();
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *f_is_device_only(PyObject *self, PyObject *args)
{
    PyObject *o;
    if (!PyArg_ParseTuple(args, "O", &o))
        return NULL;
    if (!PyObject_TypeCheck(o, &TensorType)) {
        PyErr_SetString(PyExc_TypeError, "expected a Tensor");
        return NULL;
    }
    return PyBool_FromLong(
        torch_tensor_is_device_only(((TensorObject *)o)->t));
}

static PyObject *f_tensor_dptr(PyObject *self, PyObject *args)
{
    PyObject *o;
    if (!PyArg_ParseTuple(args, "O", &o))
        return NULL;
    if (!PyObject_TypeCheck(o, &TensorType)) {
        PyErr_SetString(PyExc_TypeError, "expected a Tensor");
        return NULL;
    }
    return PyLong_FromUnsignedLongLong(
        torch_tensor_dptr(((TensorObject *)o)->t));
}

static PyObject *f_from_device(PyObject *self, PyObject *args)
{
    PyObject *dto, *shapeo;
    unsigned long long d, nbytes;
    if (!PyArg_ParseTuple(args, "OOKK", &dto, &shapeo, &d, &nbytes))
        return NULL;
    torch_dtype dt;
    if (parse_dtype(dto, &dt) < 0)
        return NULL;
    int64_t shape[TORCH_MAX_DIMS];
    int nd;
    PyObject *shargs = PyTuple_Pack(1, shapeo);
    if (!shargs)
        return NULL;
    int rc = parse_shape_args(shargs, shape, &nd);
    Py_DECREF(shargs);
    if (rc < 0)
        return NULL;
    torch_tensor *t = torch_from_device(dt, TORCH_KUDA, nd, shape,
                                        (torch_dptr)d, (size_t)nbytes);
    if (!t) {
        raise_torch();
        return NULL;
    }
    return wrap(t);
}

/* Gather embedding rows from a device-resident [V, cols] weight:
 * download each row's raw blocks and return len(ids)*cols floats as
 * bytes.  Quantized tables dequantize per row; fp32 tables (RoPE) copy
 * through.  Keeps the host footprint to a single row. */
static PyObject *f_kuda_download_rows(PyObject *self, PyObject *args)
{
    unsigned long long d, row_bytes;
    PyObject *ids, *dto;
    long long cols;
    if (!PyArg_ParseTuple(args, "KKOOL", &d, &row_bytes, &ids, &dto, &cols))
        return NULL;
    torch_dtype dt;
    if (parse_dtype(dto, &dt) < 0)
        return NULL;
    int is_f32 = dt == TORCH_F32;
    if ((!torch_dtype_is_quant(dt) && !is_f32) || cols <= 0 ||
        (!is_f32 && cols % 256 != 0) ||
        (is_f32 && row_bytes != (unsigned long long)cols * 4)) {
        PyErr_SetString(PyExc_ValueError,
                        "download_rows: quant cols%256==0 or fp32 "
                        "row_bytes==cols*4 required");
        return NULL;
    }
    PyObject *fast = PySequence_Fast(ids, "ids must be a sequence");
    if (!fast)
        return NULL;
    Py_ssize_t nids = PySequence_Fast_GET_SIZE(fast);
    size_t rowf = (size_t)cols * 4;
    size_t accn = (size_t)nids * rowf;
    float *acc = malloc(accn ? accn : 1);
    uint8_t *raw = malloc(row_bytes ? row_bytes : 1);
    if (!acc || !raw) {
        free(acc);
        free(raw);
        Py_DECREF(fast);
        return PyErr_NoMemory();
    }
    int ok = 1;
    for (Py_ssize_t i = 0; i < nids; i++) {
        long long id = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(fast, i));
        if (id == -1 && PyErr_Occurred()) {
            ok = 0;
            break;
        }
        if (torch_kuda_download(raw, (torch_dptr)d + (size_t)id * row_bytes,
                                (size_t)row_bytes) != 0) {
            raise_torch();
            ok = 0;
            break;
        }
        if (is_f32)
            memcpy(acc + (size_t)i * cols, raw, rowf);
        else
            torch_quant_dequantize_row(dt, raw, acc + (size_t)i * cols, cols);
    }
    Py_DECREF(fast);
    PyObject *res = NULL;
    if (ok)
        res = PyBytes_FromStringAndSize((const char *)acc, (size_t)nids * rowf);
    free(acc);
    free(raw);
    return res;
}

static PyMethodDef module_methods[] = {
    {"_from_flat", f_from_flat, METH_VARARGS, NULL},
    {"zeros", _PyCFunction_CAST(f_zeros), METH_VARARGS | METH_KEYWORDS, NULL},
    {"ones", _PyCFunction_CAST(f_ones), METH_VARARGS | METH_KEYWORDS, NULL},
    {"empty", _PyCFunction_CAST(f_empty), METH_VARARGS | METH_KEYWORDS, NULL},
    {"full", _PyCFunction_CAST(f_full), METH_VARARGS | METH_KEYWORDS, NULL},
    {"scalar", f_scalar, METH_VARARGS, NULL},
    {"arange", f_arange, METH_VARARGS, NULL},
    {"randn", f_randn, METH_VARARGS, NULL},
    {"manual_seed", f_manual_seed, METH_VARARGS, NULL},
    {"frombuffer", _PyCFunction_CAST(f_frombuffer),
     METH_VARARGS | METH_KEYWORDS, NULL},
    {"cat", f_cat, METH_VARARGS, NULL},
    {"matmul", f_matmul, METH_VARARGS, NULL},
    {"mm", f_matmul, METH_VARARGS, NULL},
    {"dot", f_dot, METH_VARARGS, NULL},
    {"linear", f_linear, METH_VARARGS, NULL},
    {"softmax", f_softmax, METH_VARARGS, NULL},
    {"layer_norm", f_layer_norm, METH_VARARGS, NULL},
    {"rms_norm", f_rms_norm, METH_VARARGS, NULL},
    {"add", f_add, METH_VARARGS, NULL},
    {"sub", f_sub, METH_VARARGS, NULL},
    {"mul", f_mul, METH_VARARGS, NULL},
    {"div", f_div, METH_VARARGS, NULL},
    {"eq", f_eq, METH_VARARGS, NULL},
    {"ne", f_ne, METH_VARARGS, NULL},
    {"lt", f_lt, METH_VARARGS, NULL},
    {"le", f_le, METH_VARARGS, NULL},
    {"gt", f_gt, METH_VARARGS, NULL},
    {"ge", f_ge, METH_VARARGS, NULL},
    {"is_tensor", f_is_tensor, METH_VARARGS, NULL},
    {"device", f_device, METH_VARARGS, NULL},
    {"_kuda_available", f_kuda_available, METH_NOARGS, NULL},
    {"_kuda_device_name", f_kuda_device_name, METH_NOARGS, NULL},
    {"_kuda_alloc", f_kuda_alloc, METH_VARARGS, NULL},
    {"_kuda_upload_at", f_kuda_upload_at, METH_VARARGS, NULL},
    {"_kuda_free", f_kuda_free, METH_VARARGS, NULL},
    {"_kuda_memset", f_kuda_memset, METH_VARARGS, NULL},
    {"_from_device", f_from_device, METH_VARARGS, NULL},
    {"_kuda_download_rows", f_kuda_download_rows, METH_VARARGS, NULL},
    {"_is_device_only", f_is_device_only, METH_VARARGS, NULL},
    {"_tensor_dptr", f_tensor_dptr, METH_VARARGS, NULL},
    {"set_num_threads", f_set_num_threads, METH_VARARGS, NULL},
    {"get_num_threads", f_get_num_threads, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef torchmodule = {
    PyModuleDef_HEAD_INIT,
    "_torch",
    "EwokOS PyTorch-compatible subset (inference, KUDA dispatch)",
    -1,
    module_methods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__torch(void)
{
    if (PyType_Ready(&TensorType) < 0 ||
        PyType_Ready(&DtypeType) < 0 ||
        PyType_Ready(&DeviceType) < 0)
        return NULL;
    PyObject_Init((PyObject *)&dtype_f32, &DtypeType);
    PyObject_Init((PyObject *)&dtype_i64, &DtypeType);
    PyObject_Init((PyObject *)&dtype_q4_k, &DtypeType);
    PyObject_Init((PyObject *)&dtype_q6_k, &DtypeType);
    PyObject_Init((PyObject *)&device_cpu, &DeviceType);
    PyObject_Init((PyObject *)&device_kuda, &DeviceType);

    PyObject *m = PyModule_Create(&torchmodule);
    if (!m)
        return NULL;
    PyModule_AddObject(m, "Tensor", Py_NewRef((PyObject *)&TensorType));
    PyModule_AddObject(m, "float32", Py_NewRef((PyObject *)&dtype_f32));
    PyModule_AddObject(m, "int64", Py_NewRef((PyObject *)&dtype_i64));
    PyModule_AddObject(m, "q4_k", Py_NewRef((PyObject *)&dtype_q4_k));
    PyModule_AddObject(m, "q6_k", Py_NewRef((PyObject *)&dtype_q6_k));
    PyModule_AddObject(m, "_device_cpu", Py_NewRef((PyObject *)&device_cpu));
    PyModule_AddObject(m, "_device_kuda", Py_NewRef((PyObject *)&device_kuda));
    return m;
}