/*
 * tensor.c - storage/refcount, factories, views and shape ops.
 * Host master copy model by default; KUDA large-model loads opt into
 * device-only storage (data==NULL, dptr owns the bytes, see torch.h).
 */
#include "torch_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>

static char errbuf[256];

const char *torch_last_error(void)
{
    return errbuf;
}

void torch_set_error(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(errbuf, sizeof(errbuf), fmt, ap);
    va_end(ap);
}

size_t torch_dtype_size(torch_dtype dt)
{
    return dt == TORCH_I64 ? 8 : 4;
}

int64_t torch_tensor_numel(const torch_tensor *t)
{
    int64_t n = 1;
    for (int i = 0; i < t->ndim; i++)
        n *= t->shape[i];
    return n;
}

int torch_tensor_is_contiguous(const torch_tensor *t)
{
    int64_t acc = 1;
    for (int i = t->ndim - 1; i >= 0; i--) {
        if (t->shape[i] != 1 && t->strides[i] != acc)
            return 0;
        acc *= t->shape[i];
    }
    return 1;
}

void *torch_tensor_data(const torch_tensor *t)
{
    if (!t->storage->data)
        return NULL;                 /* device-only: no host master copy */
    return (char *)t->storage->data + (size_t)t->offset * torch_dtype_size(t->dtype);
}

torch_dptr torch_tensor_dptr(const torch_tensor *t)
{
    return t && t->storage ? t->storage->dptr : 0;
}

int torch_tensor_is_device_only(const torch_tensor *t)
{
    return t && t->storage && t->storage->dptr && !t->storage->data;
}

int64_t torch_tensor_flat_offset(const torch_tensor *t, const int64_t *idx)
{
    int64_t off = t->offset;
    for (int i = 0; i < t->ndim; i++)
        off += idx[i] * t->strides[i];
    return off;
}

double torch_tensor_get(const torch_tensor *t, int64_t i)
{
    int64_t off;
    if (torch_tensor_is_contiguous(t)) {
        off = t->offset + i;
    } else {
        int64_t idx[TORCH_MAX_DIMS];
        int64_t rem = i;
        for (int d = t->ndim - 1; d >= 0; d--) {
            idx[d] = rem % t->shape[d];
            rem /= t->shape[d];
        }
        off = torch_tensor_flat_offset(t, idx);
    }
    if (!t->storage->data) {
        /* device-only: fetch the single element on demand */
        size_t es = torch_dtype_size(t->dtype);
        unsigned char tmp[8];
        if (torch_kuda_download(tmp, t->storage->dptr + (size_t)off * es,
                                es) != 0)
            return 0.0;
        if (t->dtype == TORCH_I64) {
            int64_t v;
            memcpy(&v, tmp, 8);
            return (double)v;
        }
        float f;
        memcpy(&f, tmp, 4);
        return (double)f;
    }
    if (t->dtype == TORCH_I64)
        return (double)((int64_t *)t->storage->data)[off];
    return ((float *)t->storage->data)[off];
}

static void storage_release(torch_storage *s)
{
    if (--s->refcount > 0)
        return;
    torch_kuda_cache_invalidate(s);
    if (s->dptr)
        torch_kuda_release(s->dptr);   /* device-only storage owns the buffer */
    if (s->release)
        s->release(s->owner);
    else
        free(s->data);
    free(s);
}

static torch_storage *storage_alloc(size_t nbytes)
{
    torch_storage *s = calloc(1, sizeof(*s));
    if (!s) {
        torch_set_error("out of memory (storage)");
        return NULL;
    }
    s->data = calloc(1, nbytes ? nbytes : 1);
    if (!s->data) {
        free(s);
        torch_set_error("out of memory (%zu bytes)", nbytes);
        return NULL;
    }
    s->nbytes = nbytes;
    s->refcount = 1;
    return s;
}

static void contiguous_strides(int ndim, const int64_t *shape, int64_t *strides)
{
    int64_t acc = 1;
    for (int i = ndim - 1; i >= 0; i--) {
        strides[i] = acc;
        acc *= shape[i];
    }
}

static int check_shape(int ndim, const int64_t *shape)
{
    if (ndim < 0 || ndim > TORCH_MAX_DIMS) {
        torch_set_error("ndim %d out of range 0..%d", ndim, TORCH_MAX_DIMS);
        return -1;
    }
    for (int i = 0; i < ndim; i++) {
        if (shape[i] < 0) {
            torch_set_error("negative size in dim %d", i);
            return -1;
        }
    }
    return 0;
}

torch_tensor *torch_tensor_new(torch_dtype dt, torch_device dev,
                               int ndim, const int64_t *shape)
{
    if (check_shape(ndim, shape) != 0)
        return NULL;
    int64_t n = 1;
    for (int i = 0; i < ndim; i++)
        n *= shape[i];
    torch_storage *s = storage_alloc((size_t)n * torch_dtype_size(dt));
    if (!s)
        return NULL;
    torch_tensor *t = calloc(1, sizeof(*t));
    if (!t) {
        storage_release(s);
        torch_set_error("out of memory (tensor)");
        return NULL;
    }
    t->dtype = dt;
    t->device = dev;
    t->ndim = ndim;
    memcpy(t->shape, shape, (size_t)ndim * sizeof(int64_t));
    contiguous_strides(ndim, shape, t->strides);
    t->storage = s;
    t->refcount = 1;
    return t;
}

torch_tensor *torch_tensor_view(torch_dtype dt, torch_device dev,
                                int ndim, const int64_t *shape,
                                const int64_t *strides, int64_t offset,
                                torch_storage *storage)
{
    if (check_shape(ndim, shape) != 0)
        return NULL;
    torch_tensor *t = calloc(1, sizeof(*t));
    if (!t) {
        torch_set_error("out of memory (view)");
        return NULL;
    }
    t->dtype = dt;
    t->device = dev;
    t->ndim = ndim;
    memcpy(t->shape, shape, (size_t)ndim * sizeof(int64_t));
    memcpy(t->strides, strides, (size_t)ndim * sizeof(int64_t));
    t->offset = offset;
    t->storage = storage;
    storage->refcount++;
    t->refcount = 1;
    return t;
}

void torch_tensor_retain(torch_tensor *t)
{
    if (t)
        t->refcount++;
}

void torch_tensor_release(torch_tensor *t)
{
    if (!t || --t->refcount > 0)
        return;
    storage_release(t->storage);
    free(t);
}

/* Download a device-only tensor into a fresh host-master contiguous
 * tensor (same shape/dtype/device tag).  Bulk-transfers each innermost
 * stride-1 run; strided views (e.g. one attention head out of a KV pool)
 * cost one transfer per row, never the whole parent span. */
static torch_tensor *device_download_host(const torch_tensor *t)
{
    torch_tensor *c = torch_tensor_new(t->dtype, t->device, t->ndim,
                                       t->shape);
    if (!c)
        return NULL;
    int64_t n = torch_tensor_numel(t);
    if (n == 0)
        return c;
    size_t es = torch_dtype_size(t->dtype);
    int last = t->ndim - 1;
    int64_t inner = (t->ndim > 0 && t->strides[last] == 1)
        ? t->shape[last] : 1;
    if (inner < 1)
        inner = 1;
    int64_t idx[TORCH_MAX_DIMS] = {0};
    int64_t done = 0;
    while (done < n) {
        int64_t off = t->offset;
        for (int d = 0; d < t->ndim; d++)
            off += idx[d] * t->strides[d];
        if (torch_kuda_download((char *)c->storage->data + (size_t)done * es,
                                t->storage->dptr + (size_t)off * es,
                                (size_t)inner * es) != 0) {
            torch_tensor_release(c);
            return NULL;
        }
        done += inner;
        if (inner > 1) {
            /* consumed a whole innermost row: carry into the outer dims */
            for (int d = last - 1; d >= 0; d--) {
                if (++idx[d] < t->shape[d])
                    break;
                idx[d] = 0;
            }
        } else {
            for (int d = last; d >= 0; d--) {
                if (++idx[d] < t->shape[d])
                    break;
                idx[d] = 0;
            }
        }
    }
    return c;
}

torch_tensor *torch_tensor_clone(const torch_tensor *t)
{
    if (torch_dtype_is_quant(t->dtype)) {
        /* opaque weight blob: copy the raw super-blocks, not elements */
        int64_t n = torch_tensor_numel(t);
        size_t nb = torch_quant_nbytes(t->dtype, n);
        void *buf = malloc(nb ? nb : 1);
        if (!buf) {
            torch_set_error("out of memory (quant clone)");
            return NULL;
        }
        if (torch_tensor_is_device_only(t)) {
            size_t blk = t->dtype == TORCH_Q4_K ? 144 : 210;
            size_t off = (size_t)(t->offset / 256) * blk;
            if (torch_kuda_download(buf, t->storage->dptr + off, nb) != 0) {
                free(buf);
                return NULL;
            }
        } else {
            memcpy(buf, torch_tensor_data(t), nb);
        }
        return torch_from_blob(t->dtype, t->device, t->ndim, t->shape,
                               buf, nb, free, NULL);
    }
    if (torch_tensor_is_device_only(t))
        return device_download_host(t);
    torch_tensor *c = torch_tensor_new(t->dtype, t->device, t->ndim, t->shape);
    if (!c)
        return NULL;
    if (torch_copy_(c, t) != 0) {
        torch_tensor_release(c);
        return NULL;
    }
    return c;
}

torch_tensor *torch_tensor_contiguous(const torch_tensor *t)
{
    if (torch_tensor_is_contiguous(t)) {
        /* device-only fp32/i64: compute paths read host buffers, so
         * materialize a host copy on demand (bounded by the view).
         * Quant weights keep device storage: pin_input uses the dptr. */
        if (torch_tensor_is_device_only(t) && !torch_dtype_is_quant(t->dtype))
            return torch_tensor_clone(t);
        torch_tensor_retain((torch_tensor *)t);
        return (torch_tensor *)t;
    }
    return torch_tensor_clone(t);
}

torch_tensor *torch_tensor_to(const torch_tensor *t, torch_device dev)
{
    if (t->device == dev) {
        torch_tensor_retain((torch_tensor *)t);
        return (torch_tensor *)t;
    }
    if (torch_dtype_is_quant(t->dtype)) {
        /* host-master weight blob: retag the device, share the storage */
        return torch_tensor_view(t->dtype, dev, t->ndim, t->shape,
                                 t->strides, t->offset, t->storage);
    }
    torch_tensor *c = torch_tensor_clone(t);
    if (c)
        c->device = dev;
    return c;
}

/* --- factories ---------------------------------------------------------- */

torch_tensor *torch_full(torch_dtype dt, torch_device dev, int ndim,
                         const int64_t *shape, double value)
{
    torch_tensor *t = torch_tensor_new(dt, dev, ndim, shape);
    if (!t)
        return NULL;
    torch_fill_(t, value);
    return t;
}

torch_tensor *torch_zeros(torch_dtype dt, torch_device dev, int ndim,
                          const int64_t *shape)
{
    return torch_full(dt, dev, ndim, shape, 0.0);
}

torch_tensor *torch_ones(torch_dtype dt, torch_device dev, int ndim,
                         const int64_t *shape)
{
    return torch_full(dt, dev, ndim, shape, 1.0);
}

torch_tensor *torch_scalar(torch_dtype dt, torch_device dev, double value)
{
    return torch_full(dt, dev, 0, NULL, value);
}

torch_tensor *torch_arange(torch_device dev, double start, double end,
                           double step)
{
    if (step == 0.0) {
        torch_set_error("arange: step must be nonzero");
        return NULL;
    }
    double span = (end - start) / step;
    if (span < 0)
        span = 0;
    int64_t n = (int64_t)ceil(span);
    torch_tensor *t = torch_tensor_new(TORCH_F32, dev, 1, &n);
    if (!t)
        return NULL;
    float *p = torch_tensor_data(t);
    for (int64_t i = 0; i < n; i++)
        p[i] = (float)(start + (double)i * step);
    return t;
}

/* xorshift64* + Box-Muller; NOT MT19937 (documented deviation: streams are
 * reproducible across devices but do not match upstream torch values). */
static uint64_t rng_state = 0x853c49e6748fea9bULL;

void torch_manual_seed(uint64_t seed)
{
    rng_state = seed ? seed : 0x853c49e6748fea9bULL;
}

static double rng_uniform(void)
{
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    uint64_t r = x * 0x2545f4914f6cdd1dULL;
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

torch_tensor *torch_randn(torch_device dev, int ndim, const int64_t *shape)
{
    torch_tensor *t = torch_tensor_new(TORCH_F32, dev, ndim, shape);
    if (!t)
        return NULL;
    int64_t n = torch_tensor_numel(t);
    float *p = torch_tensor_data(t);
    for (int64_t i = 0; i < n; i += 2) {
        double u1 = rng_uniform();
        double u2 = rng_uniform();
        if (u1 < 1e-12)
            u1 = 1e-12;
        double r = sqrt(-2.0 * log(u1));
        p[i] = (float)(r * cos(2.0 * 3.14159265358979323846 * u2));
        if (i + 1 < n)
            p[i + 1] = (float)(r * sin(2.0 * 3.14159265358979323846 * u2));
    }
    return t;
}

torch_tensor *torch_from_blob(torch_dtype dt, torch_device dev, int ndim,
                              const int64_t *shape, void *data, size_t nbytes,
                              void (*release)(void *), void *owner)
{
    if (check_shape(ndim, shape) != 0)
        return NULL;
    int64_t n = 1;
    for (int i = 0; i < ndim; i++)
        n *= shape[i];
    size_t need = torch_dtype_is_quant(dt) ? torch_quant_nbytes(dt, n)
                                           : (size_t)n * torch_dtype_size(dt);
    if (need > nbytes) {
        torch_set_error("from_blob: buffer too small");
        return NULL;
    }
    torch_storage *s = calloc(1, sizeof(*s));
    torch_tensor *t = calloc(1, sizeof(*t));
    if (!s || !t) {
        free(s);
        free(t);
        torch_set_error("out of memory (from_blob)");
        return NULL;
    }
    s->data = data;
    s->nbytes = nbytes;
    s->refcount = 1;
    s->release = release;
    s->owner = owner;
    t->dtype = dt;
    t->device = dev;
    t->ndim = ndim;
    memcpy(t->shape, shape, (size_t)ndim * sizeof(int64_t));
    contiguous_strides(ndim, shape, t->strides);
    t->storage = s;
    t->refcount = 1;
    return t;
}

torch_tensor *torch_from_device(torch_dtype dt, torch_device dev, int ndim,
                                const int64_t *shape, torch_dptr dptr,
                                size_t nbytes)
{
    if (check_shape(ndim, shape) != 0)
        return NULL;
    if (!dptr) {
        torch_set_error("from_device: null device pointer");
        return NULL;
    }
    torch_storage *s = calloc(1, sizeof(*s));
    torch_tensor *t = calloc(1, sizeof(*t));
    if (!s || !t) {
        free(s);
        free(t);
        torch_set_error("out of memory (from_device)");
        return NULL;
    }
    s->data = NULL;                  /* device-only: canonical bytes on KUDA */
    s->dptr = dptr;
    s->nbytes = nbytes;
    s->refcount = 1;
    t->dtype = dt;
    t->device = dev;
    t->ndim = ndim;
    memcpy(t->shape, shape, (size_t)ndim * sizeof(int64_t));
    contiguous_strides(ndim, shape, t->strides);
    t->storage = s;
    t->refcount = 1;
    return t;
}

/* --- shape ops ---------------------------------------------------------- */

torch_tensor *torch_reshape(const torch_tensor *t, int ndim,
                            const int64_t *shape)
{
    if (ndim < 0 || ndim > TORCH_MAX_DIMS) {
        torch_set_error("reshape: ndim %d out of range", ndim);
        return NULL;
    }
    int64_t n = 1, unknown = -1;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] == -1) {
            if (unknown >= 0) {
                torch_set_error("reshape: more than one -1");
                return NULL;
            }
            unknown = i;
        } else {
            n *= shape[i];
        }
    }
    int64_t total = torch_tensor_numel(t);
    int64_t fixed[TORCH_MAX_DIMS];
    memcpy(fixed, shape, (size_t)ndim * sizeof(int64_t));
    if (unknown >= 0) {
        if (n == 0 || total % n != 0) {
            torch_set_error("reshape: cannot infer dim");
            return NULL;
        }
        fixed[unknown] = total / n;
        n = total;
    }
    if (n != total) {
        torch_set_error("reshape: numel mismatch (%lld vs %lld)",
                        (long long)n, (long long)total);
        return NULL;
    }
    if (check_shape(ndim, fixed) != 0)
        return NULL;
    if (torch_tensor_is_contiguous(t)) {
        int64_t strides[TORCH_MAX_DIMS];
        contiguous_strides(ndim, fixed, strides);
        return torch_tensor_view(t->dtype, t->device, ndim, fixed, strides,
                                 t->offset, t->storage);
    }
    torch_tensor *c = torch_tensor_clone(t);
    if (!c)
        return NULL;
    torch_tensor *r = torch_reshape(c, ndim, fixed);
    torch_tensor_release(c);
    return r;
}

static int norm_dim(const torch_tensor *t, int dim)
{
    if (dim < 0)
        dim += t->ndim;
    return dim;
}

torch_tensor *torch_transpose(const torch_tensor *t, int d0, int d1)
{
    d0 = norm_dim(t, d0);
    d1 = norm_dim(t, d1);
    if (d0 < 0 || d0 >= t->ndim || d1 < 0 || d1 >= t->ndim) {
        torch_set_error("transpose: dim out of range");
        return NULL;
    }
    int64_t shape[TORCH_MAX_DIMS], strides[TORCH_MAX_DIMS];
    memcpy(shape, t->shape, (size_t)t->ndim * sizeof(int64_t));
    memcpy(strides, t->strides, (size_t)t->ndim * sizeof(int64_t));
    int64_t tmp = shape[d0]; shape[d0] = shape[d1]; shape[d1] = tmp;
    tmp = strides[d0]; strides[d0] = strides[d1]; strides[d1] = tmp;
    return torch_tensor_view(t->dtype, t->device, t->ndim, shape, strides,
                             t->offset, t->storage);
}

torch_tensor *torch_permute(const torch_tensor *t, const int *dims)
{
    int seen[TORCH_MAX_DIMS] = {0};
    int64_t shape[TORCH_MAX_DIMS], strides[TORCH_MAX_DIMS];
    for (int i = 0; i < t->ndim; i++) {
        int d = dims[i] < 0 ? dims[i] + t->ndim : dims[i];
        if (d < 0 || d >= t->ndim || seen[d]) {
            torch_set_error("permute: invalid permutation");
            return NULL;
        }
        seen[d] = 1;
        shape[i] = t->shape[d];
        strides[i] = t->strides[d];
    }
    return torch_tensor_view(t->dtype, t->device, t->ndim, shape, strides,
                             t->offset, t->storage);
}

torch_tensor *torch_select(const torch_tensor *t, int dim, int64_t index)
{
    dim = norm_dim(t, dim);
    if (dim < 0 || dim >= t->ndim || t->ndim == 0) {
        torch_set_error("select: dim out of range");
        return NULL;
    }
    if (index < 0)
        index += t->shape[dim];
    if (index < 0 || index >= t->shape[dim]) {
        torch_set_error("select: index %lld out of range", (long long)index);
        return NULL;
    }
    int64_t shape[TORCH_MAX_DIMS], strides[TORCH_MAX_DIMS];
    int nd = 0;
    for (int i = 0; i < t->ndim; i++) {
        if (i == dim)
            continue;
        shape[nd] = t->shape[i];
        strides[nd] = t->strides[i];
        nd++;
    }
    return torch_tensor_view(t->dtype, t->device, nd, shape, strides,
                             t->offset + index * t->strides[dim], t->storage);
}

torch_tensor *torch_slice(const torch_tensor *t, int dim, int64_t start,
                          int64_t end, int64_t step)
{
    dim = norm_dim(t, dim);
    if (dim < 0 || dim >= t->ndim || step <= 0) {
        torch_set_error("slice: bad dim or step");
        return NULL;
    }
    int64_t n = t->shape[dim];
    if (start < 0)
        start += n;
    if (end < 0)
        end += n;
    if (start < 0)
        start = 0;
    if (end > n)
        end = n;
    if (end < start)
        end = start;
    int64_t shape[TORCH_MAX_DIMS], strides[TORCH_MAX_DIMS];
    memcpy(shape, t->shape, (size_t)t->ndim * sizeof(int64_t));
    memcpy(strides, t->strides, (size_t)t->ndim * sizeof(int64_t));
    shape[dim] = (end - start + step - 1) / step;
    strides[dim] = t->strides[dim] * step;
    return torch_tensor_view(t->dtype, t->device, t->ndim, shape, strides,
                             t->offset + start * t->strides[dim], t->storage);
}

torch_tensor *torch_flatten(const torch_tensor *t, int start, int end)
{
    if (t->ndim == 0)
        return torch_reshape(t, 1, (int64_t[]){1});
    start = norm_dim(t, start);
    end = norm_dim(t, end);
    if (start < 0 || start >= t->ndim || end < start || end >= t->ndim) {
        torch_set_error("flatten: bad dim range");
        return NULL;
    }
    int64_t shape[TORCH_MAX_DIMS];
    int nd = 0;
    for (int i = 0; i < start; i++)
        shape[nd++] = t->shape[i];
    int64_t mid = 1;
    for (int i = start; i <= end; i++)
        mid *= t->shape[i];
    shape[nd++] = mid;
    for (int i = end + 1; i < t->ndim; i++)
        shape[nd++] = t->shape[i];
    return torch_reshape(t, nd, shape);
}

torch_tensor *torch_cat(torch_tensor *const *ts, int n, int dim)
{
    if (n <= 0) {
        torch_set_error("cat: empty list");
        return NULL;
    }
    torch_dtype dt = ts[0]->dtype;
    torch_device dev = ts[0]->device;
    int ndim = ts[0]->ndim;
    for (int i = 1; i < n; i++) {
        if (ts[i]->device > dev)
            dev = ts[i]->device;
        if (ts[i]->dtype != dt || ts[i]->ndim != ndim) {
            torch_set_error("cat: dtype/ndim mismatch");
            return NULL;
        }
    }
    dim = norm_dim(ts[0], dim);
    if (ndim == 0)
        dim = 0; /* scalars stack into 1-D */
    if (dim < 0 || dim >= (ndim ? ndim : 1)) {
        torch_set_error("cat: dim out of range");
        return NULL;
    }
    int64_t shape[TORCH_MAX_DIMS];
    if (ndim == 0) {
        shape[0] = n;
        ndim = 1;
    } else {
        memcpy(shape, ts[0]->shape, (size_t)ndim * sizeof(int64_t));
        shape[dim] = 0;
        for (int i = 0; i < n; i++) {
            for (int d = 0; d < ndim; d++) {
                if (d != dim && ts[i]->shape[d] != ts[0]->shape[d]) {
                    torch_set_error("cat: shape mismatch outside dim %d", dim);
                    return NULL;
                }
            }
            shape[dim] += ts[i]->shape[dim];
        }
    }
    /* device-resident inputs keep the result on device.  Fast path:
     * dim-0 concat of contiguous parts (paged KV block gather) is a bulk
     * copy per part; anything else downloads the device parts and recurses
     * through the host path (result host-master, bounded by the parts). */
    int any_dev = 0;
    for (int i = 0; i < n; i++)
        any_dev |= torch_tensor_is_device_only(ts[i]);
    if (any_dev) {
        if (torch_dtype_is_quant(dt) || dev != TORCH_KUDA) {
            torch_set_error("cat: device-resident cat needs fp32/i64 on kuda");
            return NULL;
        }
        int all_contig = ndim > 0;
        for (int i = 0; i < n; i++)
            all_contig &= torch_tensor_is_contiguous(ts[i]);
        if (dim == 0 && all_contig) {
            size_t es = torch_dtype_size(dt);
            int64_t total = 1;
            for (int d = 0; d < ndim; d++)
                total *= shape[d];
            torch_dptr dptr = 0;
            if (torch_kuda_alloc((size_t)total * es, &dptr) != 0)
                return NULL;
            torch_tensor *out = torch_from_device(dt, TORCH_KUDA, ndim,
                                                  shape, dptr,
                                                  (size_t)total * es);
            if (!out) {
                torch_kuda_release(dptr);
                return NULL;
            }
            size_t off = 0;
            for (int i = 0; i < n; i++) {
                size_t nb = (size_t)torch_tensor_numel(ts[i]) * es;
                int rc;
                if (torch_tensor_is_device_only(ts[i]))
                    rc = torch_kuda_copy_dtod(
                        dptr + off,
                        ts[i]->storage->dptr + (size_t)ts[i]->offset * es,
                        nb);
                else
                    rc = torch_kuda_upload_at(
                        dptr, off,
                        (char *)ts[i]->storage->data +
                            (size_t)ts[i]->offset * es, nb);
                if (rc != 0) {
                    torch_tensor_release(out);
                    return NULL;
                }
                off += nb;
            }
            return out;
        }
        torch_tensor **hs = malloc((size_t)n * sizeof(*hs));
        if (!hs) {
            torch_set_error("out of memory (cat)");
            return NULL;
        }
        int ok = 1;
        for (int i = 0; i < n; i++) {
            if (torch_tensor_is_device_only(ts[i])) {
                hs[i] = device_download_host(ts[i]);
                if (!hs[i])
                    ok = 0;
            } else {
                hs[i] = ts[i];
                torch_tensor_retain(ts[i]);
            }
        }
        torch_tensor *out = ok ? torch_cat(hs, n, dim) : NULL;
        for (int i = 0; i < n; i++)
            if (hs[i])
                torch_tensor_release(hs[i]);
        free(hs);
        return out;
    }
    torch_tensor *out = torch_tensor_new(dt, dev, ndim, shape);
    if (!out)
        return NULL;
    size_t es = torch_dtype_size(dt);
    if (ndim == 1 && ts[0]->ndim == 0) {
        /* scalars stack into 1-D */
        for (int i = 0; i < n; i++) {
            const torch_tensor *s = ts[i];
            double v = s->dtype == TORCH_I64
                ? (double)((int64_t *)s->storage->data)[s->offset]
                : ((float *)s->storage->data)[s->offset];
            if (dt == TORCH_I64)
                ((int64_t *)torch_tensor_data(out))[i] = (int64_t)v;
            else
                ((float *)torch_tensor_data(out))[i] = (float)v;
        }
        return out;
    }
    /* per-input base along dim; walk output coordinates odometer-style */
    int64_t *bases = malloc((size_t)n * sizeof(int64_t));
    if (!bases) {
        torch_tensor_release(out);
        torch_set_error("out of memory (cat)");
        return NULL;
    }
    bases[0] = 0;
    for (int i = 1; i < n; i++)
        bases[i] = bases[i - 1] + ts[i - 1]->shape[dim];
    int64_t total = torch_tensor_numel(out);
    int64_t idx[TORCH_MAX_DIMS] = {0};
    for (int64_t e = 0; e < total; e++) {
        int64_t along = idx[dim];
        int which = 0;
        while (which + 1 < n && along >= bases[which + 1])
            which++;
        const torch_tensor *s = ts[which];
        int64_t soff = s->offset;
        for (int d = 0; d < ndim; d++)
            soff += (d == dim ? along - bases[which] : idx[d]) * s->strides[d];
        int64_t doff = torch_tensor_flat_offset(out, idx);
        memcpy((char *)torch_tensor_data(out) + (size_t)doff * es,
               (const char *)s->storage->data + (size_t)soff * es, es);
        for (int d = ndim - 1; d >= 0; d--) {
            if (++idx[d] < shape[d])
                break;
            idx[d] = 0;
        }
    }
    free(bases);
    return out;
}

/* --- in-place ----------------------------------------------------------- */

int torch_fill_(torch_tensor *t, double value)
{
    if (torch_dtype_is_quant(t->dtype)) {
        torch_set_error("fill_: quantized weights are opaque");
        return -1;
    }
    torch_kuda_cache_invalidate(t->storage);
    int64_t n = torch_tensor_numel(t);
    if (torch_tensor_is_device_only(t)) {
        /* device-resident fill: zero is a memset; other values stage a
         * contiguous host row pattern and upload (chunk-bounded). */
        size_t es = torch_dtype_size(t->dtype);
        if (!torch_tensor_is_contiguous(t)) {
            torch_set_error("fill_: device-resident dst must be contiguous");
            return -1;
        }
        if (value == 0.0)
            return torch_kuda_memset(t->storage->dptr + (size_t)t->offset * es,
                                     0, (size_t)n * es);
        char *stage = malloc((size_t)n * es ? (size_t)n * es : 1);
        if (!stage) {
            torch_set_error("out of memory (fill_ staging)");
            return -1;
        }
        if (t->dtype == TORCH_I64) {
            for (int64_t i = 0; i < n; i++)
                ((int64_t *)stage)[i] = (int64_t)value;
        } else {
            for (int64_t i = 0; i < n; i++)
                ((float *)stage)[i] = (float)value;
        }
        int rc = torch_kuda_upload_at(t->storage->dptr,
                                      (size_t)t->offset * es, stage,
                                      (size_t)n * es);
        free(stage);
        return rc;
    }
    if (torch_tensor_is_contiguous(t)) {
        if (t->dtype == TORCH_I64) {
            int64_t *p = torch_tensor_data(t);
            for (int64_t i = 0; i < n; i++)
                p[i] = (int64_t)value;
        } else {
            float *p = torch_tensor_data(t);
            for (int64_t i = 0; i < n; i++)
                p[i] = (float)value;
        }
        return 0;
    }
    int64_t idx[TORCH_MAX_DIMS] = {0};
    for (int64_t i = 0; i < n; i++) {
        int64_t off = torch_tensor_flat_offset(t, idx);
        if (t->dtype == TORCH_I64)
            ((int64_t *)t->storage->data)[off] = (int64_t)value;
        else
            ((float *)t->storage->data)[off] = (float)value;
        for (int d = t->ndim - 1; d >= 0; d--) {
            if (++idx[d] < t->shape[d])
                break;
            idx[d] = 0;
        }
    }
    return 0;
}

int torch_zero_(torch_tensor *t)
{
    return torch_fill_(t, 0.0);
}

int torch_copy_(torch_tensor *dst, const torch_tensor *src)
{
    if (torch_dtype_is_quant(dst->dtype) || torch_dtype_is_quant(src->dtype)) {
        torch_set_error("copy_: quantized weights are opaque");
        return -1;
    }
    if (src->ndim > dst->ndim) {
        torch_set_error("copy_: cannot broadcast to fewer dims");
        return -1;
    }
    int64_t n = torch_tensor_numel(dst);
    size_t es = torch_dtype_size(dst->dtype);
    int dst_dev = torch_tensor_is_device_only(dst);
    if (dst_dev && !torch_tensor_is_contiguous(dst)) {
        torch_set_error("copy_: device-resident dst must be contiguous");
        return -1;
    }
    torch_kuda_cache_invalidate(dst->storage);
    /* device->device flat bulk copy (KV block COW): same shape/dtype,
     * both contiguous, no broadcast */
    if (dst_dev && torch_tensor_is_device_only(src)
        && src->dtype == dst->dtype && src->ndim == dst->ndim
        && torch_tensor_is_contiguous(src)) {
        int same = 1;
        for (int i = 0; i < dst->ndim; i++)
            same &= src->shape[i] == dst->shape[i];
        if (same)
            return torch_kuda_copy_dtod(
                dst->storage->dptr + (size_t)dst->offset * es,
                src->storage->dptr + (size_t)src->offset * es,
                (size_t)n * es);
    }
    /* device-only src: materialize a host copy first (bounded by src) so
     * the broadcast walk below sees canonical contiguous strides */
    torch_tensor *host_src = NULL;
    if (torch_tensor_is_device_only(src)) {
        host_src = device_download_host(src);
        if (!host_src)
            return -1;
        src = host_src;
    }
    /* broadcast src onto dst's shape */
    int64_t ss[TORCH_MAX_DIMS];
    int pad = dst->ndim - src->ndim;
    for (int i = 0; i < dst->ndim; i++) {
        int64_t sz = i < pad ? 1 : src->shape[i - pad];
        int64_t st = i < pad ? 0 : src->strides[i - pad];
        if (sz != dst->shape[i] && sz != 1) {
            if (host_src)
                torch_tensor_release(host_src);
            torch_set_error("copy_: shape mismatch");
            return -1;
        }
        ss[i] = sz == 1 ? 0 : st;
    }
    /* host dst writes in place; device dst stages then uploads once */
    char *dst_data = dst_dev ? malloc((size_t)n * es ? (size_t)n * es : 1)
                             : (char *)dst->storage->data;
    if (!dst_data) {
        if (host_src)
            torch_tensor_release(host_src);
        torch_set_error("out of memory (copy_ staging)");
        return -1;
    }
    int64_t idx[TORCH_MAX_DIMS] = {0};
    int64_t soff = src->offset;
    for (int64_t i = 0; i < n; i++) {
        int64_t doff = torch_tensor_flat_offset(dst, idx);
        if (dst_dev)
            doff -= dst->offset;   /* staging is relative; upload adds it */
        double v;
        if (src->dtype == TORCH_I64)
            v = (double)((int64_t *)src->storage->data)[soff];
        else
            v = ((float *)src->storage->data)[soff];
        if (dst->dtype == TORCH_I64)
            ((int64_t *)dst_data)[doff] = (int64_t)v;
        else
            ((float *)dst_data)[doff] = (float)v;
        for (int d = dst->ndim - 1; d >= 0; d--) {
            soff += ss[d];
            if (++idx[d] < dst->shape[d])
                break;
            idx[d] = 0;
            soff -= ss[d] * dst->shape[d];
        }
    }
    int rc = 0;
    if (dst_dev) {
        rc = torch_kuda_upload_at(dst->storage->dptr,
                                  (size_t)dst->offset * es, dst_data,
                                  (size_t)n * es);
        free(dst_data);
    }
    if (host_src)
        torch_tensor_release(host_src);
    return rc;
}