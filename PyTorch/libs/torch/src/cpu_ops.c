/*
 * cpu_ops.c - portable CPU implementation of every op in the subset.
 * All compute reads the host master copy; KUDA dispatch (dispatch.c) calls
 * these as the fallback path.  Accumulation in double, storage in float.
 */
#include "torch_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

double torch_get_elem(const torch_tensor *t, int64_t off)
{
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

static void set_elem(torch_tensor *t, int64_t off, double v)
{
    if (t->dtype == TORCH_I64)
        ((int64_t *)t->storage->data)[off] = (int64_t)v;
    else
        ((float *)t->storage->data)[off] = (float)v;
}

static torch_device promote(torch_device a, torch_device b)
{
    return a > b ? a : b;
}

/* --- broadcasting binary ------------------------------------------------ */

typedef struct {
    int ndim;
    int64_t shape[TORCH_MAX_DIMS];
    int64_t sa[TORCH_MAX_DIMS];
    int64_t sb[TORCH_MAX_DIMS];
} bcast;

static int bcast_setup(const torch_tensor *a, const torch_tensor *b,
                       bcast *bc)
{
    int nd = a->ndim > b->ndim ? a->ndim : b->ndim;
    bc->ndim = nd;
    for (int i = 0; i < nd; i++) {
        int ia = i - (nd - a->ndim), ib = i - (nd - b->ndim);
        int64_t da = ia >= 0 ? a->shape[ia] : 1;
        int64_t db = ib >= 0 ? b->shape[ib] : 1;
        int64_t sa = ia >= 0 ? a->strides[ia] : 0;
        int64_t sb = ib >= 0 ? b->strides[ib] : 0;
        if (da != db && da != 1 && db != 1) {
            torch_set_error("broadcast: shape mismatch at dim %d", i);
            return -1;
        }
        bc->shape[i] = da > db ? da : db;
        bc->sa[i] = da == 1 ? 0 : sa;
        bc->sb[i] = db == 1 ? 0 : sb;
    }
    return 0;
}

static double apply_binary(int op, double x, double y)
{
    switch (op) {
    case OP_ADD: return x + y;
    case OP_SUB: return x - y;
    case OP_MUL: return x * y;
    case OP_DIV: return x / y;
    case OP_EQ:  return x == y;
    case OP_NE:  return x != y;
    case OP_LT:  return x < y;
    case OP_LE:  return x <= y;
    case OP_GT:  return x > y;
    case OP_GE:  return x >= y;
    }
    return 0.0;
}

torch_tensor *torch_cpu_binary(const torch_tensor *a, const torch_tensor *b,
                               int op)
{
    bcast bc;
    if (bcast_setup(a, b, &bc) != 0)
        return NULL;
    /* comparisons produce a float32 0/1 mask (no bool dtype in the subset) */
    torch_tensor *out = torch_tensor_new(TORCH_F32, promote(a->device, b->device),
                                         bc.ndim, bc.shape);
    if (!out)
        return NULL;
    int64_t n = torch_tensor_numel(out);
    int64_t idx[TORCH_MAX_DIMS] = {0};
    int64_t oa = a->offset, ob = b->offset;
    float *o = torch_tensor_data(out);
    for (int64_t e = 0; e < n; e++) {
        double x = torch_get_elem(a, oa);
        double y = torch_get_elem(b, ob);
        o[e] = (float)apply_binary(op, x, y);
        for (int d = bc.ndim - 1; d >= 0; d--) {
            oa += bc.sa[d];
            ob += bc.sb[d];
            if (++idx[d] < bc.shape[d])
                break;
            idx[d] = 0;
            oa -= bc.sa[d] * bc.shape[d];
            ob -= bc.sb[d] * bc.shape[d];
        }
    }
    return out;
}

/* --- unary --------------------------------------------------------------- */

static float gelu_tanh(float v)
{
    /* same tanh approximation as the KUDA gelu kernel */
    float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
    return 0.5f * v * (1.0f + tanhf(inner));
}

static float apply_unary(int op, float v)
{
    switch (op) {
    case UN_NEG:     return -v;
    case UN_ABS:     return fabsf(v);
    case UN_EXP:     return expf(v);
    case UN_LOG:     return logf(v);
    case UN_SQRT:    return sqrtf(v);
    case UN_TANH:    return tanhf(v);
    case UN_SIGMOID: return 1.0f / (1.0f + expf(-v));
    case UN_RELU:    return v > 0.0f ? v : 0.0f;
    case UN_GELU:    return gelu_tanh(v);
    case UN_SILU:    return v / (1.0f + expf(-v));
    }
    return v;
}

torch_tensor *torch_cpu_unary(const torch_tensor *t, int op)
{
    torch_tensor *c = torch_tensor_contiguous(t);
    if (!c)
        return NULL;
    torch_tensor *out = torch_tensor_new(TORCH_F32, t->device, t->ndim, t->shape);
    if (!out) {
        torch_tensor_release(c);
        return NULL;
    }
    int64_t n = torch_tensor_numel(t);
    const float *src = torch_tensor_data(c);
    float *dst = torch_tensor_data(out);
    for (int64_t i = 0; i < n; i++)
        dst[i] = apply_unary(op, src[i]);
    torch_tensor_release(c);
    return out;
}

/* --- matmul / linear ----------------------------------------------------- */

static void mm_naive(const float *A, const float *B, float *C,
                     int M, int N, int K)
{
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++)
                acc += (double)A[m * K + k] * B[k * N + n];
            C[m * N + n] = (float)acc;
        }
    }
}

torch_tensor *torch_cpu_matmul(const torch_tensor *a, const torch_tensor *b)
{
    if (a->ndim == 0 || b->ndim == 0) {
        torch_set_error("matmul: scalar operands not supported");
        return NULL;
    }
    /* promote to >=2D, remembering which dims to squeeze afterwards */
    int64_t as[TORCH_MAX_DIMS], bs[TORCH_MAX_DIMS];
    int and = a->ndim, bnd = b->ndim;
    int a_pre = 0, b_post = 0;
    memcpy(as, a->shape, (size_t)and * sizeof(int64_t));
    memcpy(bs, b->shape, (size_t)bnd * sizeof(int64_t));
    if (and == 1) {
        memmove(as + 1, as, (size_t)and * sizeof(int64_t));
        as[0] = 1;
        and = 2;
        a_pre = 1;
    }
    if (bnd == 1) {
        bs[bnd] = 1;
        bnd = 2;
        b_post = 1;
    }
    int64_t M = as[and - 2], K = as[and - 1];
    int64_t Kb = bs[bnd - 2], N = bs[bnd - 1];
    if (K != Kb) {
        torch_set_error("matmul: inner dims %lld vs %lld",
                        (long long)K, (long long)Kb);
        return NULL;
    }
    /* broadcast batch dims */
    int abn = and - 2, bbn = bnd - 2;
    int bn = abn > bbn ? abn : bbn;
    int64_t batch[TORCH_MAX_DIMS];
    int64_t astr[TORCH_MAX_DIMS], bstr[TORCH_MAX_DIMS];
    int64_t abatch[TORCH_MAX_DIMS], bbatch[TORCH_MAX_DIMS];
    memcpy(abatch, as, (size_t)abn * sizeof(int64_t));
    memcpy(bbatch, bs, (size_t)bbn * sizeof(int64_t));
    for (int i = 0; i < bn; i++) {
        int ia = i - (bn - abn), ib = i - (bn - bbn);
        int64_t da = ia >= 0 ? abatch[ia] : 1;
        int64_t db = ib >= 0 ? bbatch[ib] : 1;
        if (da != db && da != 1 && db != 1) {
            torch_set_error("matmul: batch broadcast mismatch");
            return NULL;
        }
        batch[i] = da > db ? da : db;
    }
    /* batch strides come from the contiguous copies (promoted shapes) */
    torch_tensor *ac = torch_tensor_contiguous(a);
    torch_tensor *bc = torch_tensor_contiguous(b);
    if (!ac || !bc) {
        torch_tensor_release(ac);
        torch_tensor_release(bc);
        return NULL;
    }
    /* recompute batch strides on the promoted contiguous shapes */
    int64_t acc_a = M * K, acc_b = K * N;
    for (int i = abn - 1; i >= 0; i--) {
        astr[i + (bn - abn)] = acc_a;
        acc_a *= abatch[i];
    }
    for (int i = bbn - 1; i >= 0; i--) {
        bstr[i + (bn - bbn)] = acc_b;
        acc_b *= bbatch[i];
    }
    for (int i = 0; i < bn; i++) {
        int ia = i - (bn - abn), ib = i - (bn - bbn);
        if (ia >= 0 && abatch[ia] == 1)
            astr[i] = 0;
        if (ib >= 0 && bbatch[ib] == 1)
            bstr[i] = 0;
        if (ia < 0)
            astr[i] = 0;
        if (ib < 0)
            bstr[i] = 0;
    }
    int64_t oshape[TORCH_MAX_DIMS];
    memcpy(oshape, batch, (size_t)bn * sizeof(int64_t));
    oshape[bn] = M;
    oshape[bn + 1] = N;
    torch_tensor *out = torch_tensor_new(TORCH_F32,
                                         promote(a->device, b->device),
                                         bn + 2, oshape);
    if (!out) {
        torch_tensor_release(ac);
        torch_tensor_release(bc);
        return NULL;
    }
    int64_t nbatch = 1;
    for (int i = 0; i < bn; i++)
        nbatch *= batch[i];
    const float *A = torch_tensor_data(ac);
    const float *B = torch_tensor_data(bc);
    float *C = torch_tensor_data(out);
    int64_t bidx[TORCH_MAX_DIMS] = {0};
    int64_t oa = 0, ob = 0;
    for (int64_t e = 0; e < nbatch; e++) {
        mm_naive(A + oa, B + ob, C + e * M * N, (int)M, (int)N, (int)K);
        for (int d = bn - 1; d >= 0; d--) {
            oa += astr[d];
            ob += bstr[d];
            if (++bidx[d] < batch[d])
                break;
            bidx[d] = 0;
            oa -= astr[d] * batch[d];
            ob -= bstr[d] * batch[d];
        }
    }
    torch_tensor_release(ac);
    torch_tensor_release(bc);
    /* squeeze the promoted dims back out */
    if (a_pre || b_post) {
        int64_t fs[TORCH_MAX_DIMS];
        int nd = 0;
        for (int i = 0; i < out->ndim; i++) {
            if (a_pre && i == bn)
                continue;
            if (b_post && i == bn + 1)
                continue;
            fs[nd++] = out->shape[i];
        }
        torch_tensor *r = torch_reshape(out, nd, fs);
        torch_tensor_release(out);
        return r;
    }
    return out;
}

torch_tensor *torch_cpu_linear(const torch_tensor *x, const torch_tensor *w,
                               const torch_tensor *bias)
{
    if (w->ndim != 2) {
        torch_set_error("linear: weight must be 2-D [N, K]");
        return NULL;
    }
    int64_t N = w->shape[0], K = w->shape[1];
    if (x->ndim < 1 || x->shape[x->ndim - 1] != K) {
        torch_set_error("linear: last dim of input must be %lld", (long long)K);
        return NULL;
    }
    if (bias && (bias->ndim != 1 || bias->shape[0] != N)) {
        torch_set_error("linear: bias must be [N]");
        return NULL;
    }
    torch_tensor *xc = torch_tensor_contiguous(x);
    torch_tensor *wc = torch_tensor_contiguous(w);
    torch_tensor *bc = bias ? torch_tensor_contiguous(bias) : NULL;
    if (!xc || !wc || (bias && !bc)) {
        torch_tensor_release(xc);
        torch_tensor_release(wc);
        torch_tensor_release(bc);
        return NULL;
    }
    int64_t oshape[TORCH_MAX_DIMS];
    memcpy(oshape, x->shape, (size_t)(x->ndim - 1) * sizeof(int64_t));
    oshape[x->ndim - 1] = N;
    torch_tensor *out = torch_tensor_new(TORCH_F32,
                                         promote(x->device, w->device),
                                         x->ndim, oshape);
    if (!out) {
        torch_tensor_release(xc);
        torch_tensor_release(wc);
        torch_tensor_release(bc);
        return NULL;
    }
    int64_t rows = torch_tensor_numel(x) / K;
    const float *X = torch_tensor_data(xc);
    const float *W = torch_tensor_data(wc);
    const float *B = bc ? (const float *)torch_tensor_data(bc) : NULL;
    float *Y = torch_tensor_data(out);
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t n = 0; n < N; n++) {
            double acc = B ? B[n] : 0.0;
            for (int64_t k = 0; k < K; k++)
                acc += (double)X[r * K + k] * W[n * K + k];
            Y[r * N + n] = (float)acc;
        }
    }
    torch_tensor_release(xc);
    torch_tensor_release(wc);
    torch_tensor_release(bc);
    return out;
}

/* --- reductions ---------------------------------------------------------- */

torch_tensor *torch_cpu_reduce(const torch_tensor *t, int dim, int keepdim,
                               int op)
{
    if (t->dtype != TORCH_F32) {
        torch_set_error("reductions require float32");
        return NULL;
    }
    torch_tensor *c = torch_tensor_contiguous(t);
    if (!c)
        return NULL;
    int all = dim < 0;
    if (!all) {
        dim = dim < 0 ? dim + t->ndim : dim;
        if (dim >= t->ndim) {
            torch_tensor_release(c);
            torch_set_error("reduce: dim out of range");
            return NULL;
        }
    }
    int64_t oshape[TORCH_MAX_DIMS];
    int ond = 0;
    if (all) {
        if (keepdim) {
            for (int i = 0; i < t->ndim; i++)
                oshape[ond++] = 1;
        }
    } else {
        for (int i = 0; i < t->ndim; i++) {
            if (i == dim) {
                if (keepdim)
                    oshape[ond++] = 1;
            } else {
                oshape[ond++] = t->shape[i];
            }
        }
    }
    torch_dtype odt = op == RED_ARGMAX ? TORCH_I64 : TORCH_F32;
    torch_tensor *out = torch_tensor_new(odt, t->device, ond, oshape);
    if (!out) {
        torch_tensor_release(c);
        return NULL;
    }
    const float *X = torch_tensor_data(c);
    int64_t axis, inner = 1;
    if (all) {
        axis = torch_tensor_numel(t);
    } else {
        axis = t->shape[dim];
        for (int i = dim + 1; i < t->ndim; i++)
            inner *= t->shape[i];
    }
    int64_t nout = torch_tensor_numel(out);
    for (int64_t e = 0; e < nout; e++) {
        int64_t o = all ? 0 : e / inner;
        int64_t i = all ? 0 : e % inner;
        const float *row = X + (o * axis * inner) + i;
        double acc = 0.0;
        int64_t best = 0;
        float bv = row[0];
        for (int64_t a = 0; a < axis; a++) {
            float v = row[a * inner];
            switch (op) {
            case RED_SUM:
            case RED_MEAN: acc += v; break;
            case RED_MAX:
            case RED_ARGMAX:
                if (a == 0 || v > bv) {
                    bv = v;
                    best = a;
                }
                break;
            case RED_MIN:
                if (a == 0 || v < bv) {
                    bv = v;
                    best = a;
                }
                break;
            }
        }
        double r;
        switch (op) {
        case RED_SUM:    r = acc; break;
        case RED_MEAN:   r = axis ? acc / (double)axis : 0.0; break;
        case RED_MAX:
        case RED_MIN:    r = bv; break;
        default:         r = (double)best; break;
        }
        set_elem(out, e, r);
    }
    torch_tensor_release(c);
    return out;
}

/* --- softmax / norms ----------------------------------------------------- */

static void softmax_rows(const float *x, float *y, int64_t rows, int64_t cols)
{
    for (int64_t r = 0; r < rows; r++) {
        const float *xr = x + r * cols;
        float *yr = y + r * cols;
        float max = xr[0];
        for (int64_t j = 1; j < cols; j++)
            if (xr[j] > max)
                max = xr[j];
        double sum = 0.0;
        for (int64_t j = 0; j < cols; j++) {
            yr[j] = expf(xr[j] - max);
            sum += yr[j];
        }
        float inv = (float)(1.0 / sum);
        for (int64_t j = 0; j < cols; j++)
            yr[j] *= inv;
    }
}

torch_tensor *torch_cpu_softmax(const torch_tensor *t, int dim)
{
    if (t->ndim == 0) {
        torch_set_error("softmax: needs at least 1 dim");
        return NULL;
    }
    dim = dim < 0 ? dim + t->ndim : dim;
    if (dim < 0 || dim >= t->ndim) {
        torch_set_error("softmax: dim out of range");
        return NULL;
    }
    if (dim == t->ndim - 1) {
        torch_tensor *c = torch_tensor_contiguous(t);
        if (!c)
            return NULL;
        torch_tensor *out = torch_tensor_new(TORCH_F32, t->device,
                                             t->ndim, t->shape);
        if (!out) {
            torch_tensor_release(c);
            return NULL;
        }
        int64_t cols = t->shape[dim];
        int64_t rows = torch_tensor_numel(t) / (cols ? cols : 1);
        softmax_rows(torch_tensor_data(c), torch_tensor_data(out), rows, cols);
        torch_tensor_release(c);
        return out;
    }
    /* move dim to the end, compute, permute back (result is a view) */
    int perm[TORCH_MAX_DIMS], inv[TORCH_MAX_DIMS];
    int nd = t->ndim, k = 0;
    for (int i = 0; i < nd; i++)
        if (i != dim)
            perm[k++] = i;
    perm[nd - 1] = dim;
    for (int i = 0; i < nd; i++)
        inv[perm[i]] = i;
    torch_tensor *pv = torch_permute(t, perm);
    if (!pv)
        return NULL;
    torch_tensor *sm = torch_cpu_softmax(pv, nd - 1);
    torch_tensor_release(pv);
    if (!sm)
        return NULL;
    torch_tensor *back = torch_permute(sm, inv);
    torch_tensor_release(sm);
    return back;
}

torch_tensor *torch_cpu_layer_norm(const torch_tensor *t, int64_t cols,
                                   const torch_tensor *gamma,
                                   const torch_tensor *beta, double eps)
{
    if (cols <= 0 || torch_tensor_numel(t) % cols != 0) {
        torch_set_error("layer_norm: bad normalized shape");
        return NULL;
    }
    if (gamma && gamma->dtype == TORCH_I64) {
        torch_set_error("layer_norm: weight must be float32");
        return NULL;
    }
    torch_tensor *xc = torch_tensor_contiguous(t);
    torch_tensor *gc = gamma ? torch_tensor_contiguous(gamma) : NULL;
    torch_tensor *bc = beta ? torch_tensor_contiguous(beta) : NULL;
    if (!xc || (gamma && !gc) || (beta && !bc)) {
        torch_tensor_release(xc);
        torch_tensor_release(gc);
        torch_tensor_release(bc);
        return NULL;
    }
    if ((gc && torch_tensor_numel(gc) != cols) ||
        (bc && torch_tensor_numel(bc) != cols)) {
        torch_tensor_release(xc);
        torch_tensor_release(gc);
        torch_tensor_release(bc);
        torch_set_error("layer_norm: weight/bias numel must equal %lld",
                        (long long)cols);
        return NULL;
    }
    torch_tensor *out = torch_tensor_new(TORCH_F32, t->device, t->ndim, t->shape);
    if (!out) {
        torch_tensor_release(xc);
        torch_tensor_release(gc);
        torch_tensor_release(bc);
        return NULL;
    }
    int64_t rows = torch_tensor_numel(t) / cols;
    const float *X = torch_tensor_data(xc);
    const float *G = gc ? (const float *)torch_tensor_data(gc) : NULL;
    const float *B = bc ? (const float *)torch_tensor_data(bc) : NULL;
    float *Y = torch_tensor_data(out);
    for (int64_t r = 0; r < rows; r++) {
        const float *xr = X + r * cols;
        float *yr = Y + r * cols;
        double mean = 0.0;
        for (int64_t j = 0; j < cols; j++)
            mean += xr[j];
        mean /= (double)cols;
        double var = 0.0;
        for (int64_t j = 0; j < cols; j++) {
            double d = xr[j] - mean;
            var += d * d;
        }
        var /= (double)cols;
        float inv = (float)(1.0 / sqrt(var + eps));
        for (int64_t j = 0; j < cols; j++) {
            float v = (xr[j] - (float)mean) * inv;
            if (G)
                v *= G[j];
            if (B)
                v += B[j];
            yr[j] = v;
        }
    }
    torch_tensor_release(xc);
    torch_tensor_release(gc);
    torch_tensor_release(bc);
    return out;
}

torch_tensor *torch_cpu_rms_norm(const torch_tensor *t,
                                 const torch_tensor *gamma, double eps)
{
    if (!gamma || gamma->ndim != 1 || t->ndim < 1 ||
        gamma->shape[0] != t->shape[t->ndim - 1]) {
        torch_set_error("rms_norm: gamma must match last dim");
        return NULL;
    }
    torch_tensor *xc = torch_tensor_contiguous(t);
    torch_tensor *gc = torch_tensor_contiguous(gamma);
    if (!xc || !gc) {
        torch_tensor_release(xc);
        torch_tensor_release(gc);
        return NULL;
    }
    torch_tensor *out = torch_tensor_new(TORCH_F32, t->device, t->ndim, t->shape);
    if (!out) {
        torch_tensor_release(xc);
        torch_tensor_release(gc);
        return NULL;
    }
    int64_t cols = gamma->shape[0];
    int64_t rows = torch_tensor_numel(t) / cols;
    const float *X = torch_tensor_data(xc);
    const float *G = torch_tensor_data(gc);
    float *Y = torch_tensor_data(out);
    for (int64_t r = 0; r < rows; r++) {
        const float *xr = X + r * cols;
        float *yr = Y + r * cols;
        double ss = 0.0;
        for (int64_t j = 0; j < cols; j++)
            ss += (double)xr[j] * xr[j];
        float inv = (float)(1.0 / sqrt(ss / (double)cols + eps));
        for (int64_t j = 0; j < cols; j++)
            yr[j] = xr[j] * inv * G[j];
    }
    torch_tensor_release(xc);
    torch_tensor_release(gc);
    return out;
}