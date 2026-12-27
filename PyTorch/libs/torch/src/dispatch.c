/*
 * dispatch.c - public op entry points: device selection + KUDA routing.
 *
 * Rule: an op runs on KUDA only when every operand is a float32 KUDA
 * tensor, the shapes fit the kernel contract, and the built-in operator
 * set covers the op.  Everything else runs on the CPU against the host
 * master copy.  Result device tag: KUDA if any operand is KUDA.
 *
 * Kernel launch configs match the GPU operators' parallel contracts while
 * remaining exact on the KUDA CPU sim twins:
 *   - gemv / q4k_gemv / q6k_gemv: warp-per-row (N * 32 threads, 128/block)
 *   - rmsnorm: block-per-row (gridDim.x == rows, 64/block matching Adreno
 *     __launch_bounds__(64) and llm.c)
 *   - softmax / layernorm: block-per-row (gridDim.x == rows, 128/block)
 *   - argmax_f32: single 1024-thread block
 */
#include "torch_internal.h"
#include <stdlib.h>
#include <string.h>

#define BLOCK      256
#define WARP_BLOCK 128
#define ROW_BLOCK  128
#define RMS_BLOCK  64
#define MAX_GRID_X 65535

static int grid1d(int64_t n)
{
    int64_t g = (n + BLOCK - 1) / BLOCK;
    return g < 1 ? 1 : (int)g;
}

static int grid_warps(int64_t warps, int block)
{
    int64_t threads = warps * 32;
    int64_t g = (threads + block - 1) / block;
    if (g < 1)
        g = 1;
    if (g > MAX_GRID_X)
        g = MAX_GRID_X;
    return (int)g;
}

static int can_cache_tensor(const torch_tensor *orig,
                            const torch_tensor *contig)
{
    if (orig != contig || !contig || !contig->storage)
        return 0;
    /* Quantized weights (Q4_K / Q6_K) are opaque and immutable by contract. */
    if (torch_dtype_is_quant(contig->dtype))
        return 1;
    /* Internally-owned storages invalidate on torch_fill_ / torch_copy_.
     * External from_blob F32 buffers skip caching because callers may mutate
     * them outside libtorch. */
    return contig->storage->release == NULL;
}

static int pin_input(const torch_tensor *orig, const torch_tensor *contig,
                     size_t bytes, torch_dptr *out, int *cached)
{
    /* device-only storage: the weight already lives on KUDA; use its buffer
     * directly (cached==2 marks "owned by storage", never released here). */
    if (contig && contig->storage && contig->storage->dptr &&
        !contig->storage->data) {
        size_t off;
        if (torch_dtype_is_quant(contig->dtype)) {
            size_t blk = contig->dtype == TORCH_Q4_K ? 144 : 210;
            off = (size_t)(contig->offset / 256) * blk;
        } else {
            off = (size_t)contig->offset * torch_dtype_size(contig->dtype);
        }
        *out = contig->storage->dptr + off;
        *cached = 2;
        return 0;
    }
    if (can_cache_tensor(orig, contig))
        return torch_kuda_cache_pin(contig->storage, torch_tensor_data(contig),
                                    bytes, out, cached);
    *cached = 0;
    return torch_kuda_upload(torch_tensor_data(contig), bytes, out);
}

static void unpin_input(const torch_tensor *contig, size_t bytes,
                        torch_dptr d, int cached)
{
    if (!d || cached == 2)
        return;                      /* owned by storage: leave it resident */
    torch_kuda_cache_unpin(contig ? contig->storage : NULL,
                           contig ? torch_tensor_data(contig) : NULL,
                           bytes, d, cached);
}

static int kuda_ok(const torch_tensor *t)
{
    return t && t->device == TORCH_KUDA && t->dtype == TORCH_F32;
}

static int kuda_live(void)
{
    return torch_kuda_ready() == 0;
}

/* --- elementwise add/mul (vec_add / vec_mul) ----------------------------- */

static torch_tensor *kuda_vec2(const torch_tensor *a, const torch_tensor *b,
                               const char *kname)
{
    torch_tensor *ac = torch_tensor_contiguous(a);
    torch_tensor *bc = torch_tensor_contiguous(b);
    if (!ac || !bc) {
        torch_tensor_release(ac);
        torch_tensor_release(bc);
        return NULL;
    }
    int64_t n = torch_tensor_numel(a);
    torch_tensor *out = torch_tensor_new(TORCH_F32, TORCH_KUDA,
                                         a->ndim, a->shape);
    torch_dptr da = 0, db = 0, dc = 0;
    int nn = (int)n;
    int rc = -1;
    if (!out)
        goto done;
    if (torch_kuda_upload(torch_tensor_data(ac), (size_t)n * 4, &da) != 0 ||
        torch_kuda_upload(torch_tensor_data(bc), (size_t)n * 4, &db) != 0 ||
        torch_kuda_alloc((size_t)n * 4, &dc) != 0)
        goto done;
    void *p[] = { &da, &db, &dc, &nn };
    if (torch_kuda_launch(kname, grid1d(n), BLOCK, p) != 0)
        goto done;
    if (torch_kuda_download(torch_tensor_data(out), dc, (size_t)n * 4) != 0)
        goto done;
    rc = 0;
done:
    torch_kuda_release(da);
    torch_kuda_release(db);
    torch_kuda_release(dc);
    torch_tensor_release(ac);
    torch_tensor_release(bc);
    if (rc != 0) {
        torch_tensor_release(out);
        return NULL;
    }
    return out;
}

static torch_tensor *binary(const torch_tensor *a, const torch_tensor *b,
                            int op, const char *kname)
{
    if (torch_dtype_is_quant(a->dtype) || torch_dtype_is_quant(b->dtype)) {
        torch_set_error("elementwise ops reject quantized weights");
        return NULL;
    }
    if (a->dtype == TORCH_I64 && b->dtype == TORCH_I64 && op < OP_EQ) {
        torch_set_error("int64 arithmetic is not supported in this subset");
        return NULL;
    }
    if (kname && kuda_ok(a) && kuda_ok(b) && kuda_live() &&
        a->ndim == b->ndim && torch_tensor_numel(a) == torch_tensor_numel(b)) {
        int same = 1;
        for (int i = 0; i < a->ndim; i++)
            if (a->shape[i] != b->shape[i])
                same = 0;
        if (same) {
            torch_tensor *r = kuda_vec2(a, b, kname);
            if (r)
                return r;
            /* fall through to CPU on device failure (message preserved) */
        }
    }
    return torch_cpu_binary(a, b, op);
}

torch_tensor *torch_add(const torch_tensor *a, const torch_tensor *b)
{
    return binary(a, b, OP_ADD, "vec_add");
}

torch_tensor *torch_sub(const torch_tensor *a, const torch_tensor *b)
{
    return binary(a, b, OP_SUB, NULL);
}

torch_tensor *torch_mul(const torch_tensor *a, const torch_tensor *b)
{
    return binary(a, b, OP_MUL, "vec_mul");
}

torch_tensor *torch_div(const torch_tensor *a, const torch_tensor *b)
{
    return binary(a, b, OP_DIV, NULL);
}

torch_tensor *torch_eq(const torch_tensor *a, const torch_tensor *b)
{
    return binary(a, b, OP_EQ, NULL);
}

torch_tensor *torch_ne(const torch_tensor *a, const torch_tensor *b)
{
    return binary(a, b, OP_NE, NULL);
}

torch_tensor *torch_lt(const torch_tensor *a, const torch_tensor *b)
{
    return binary(a, b, OP_LT, NULL);
}

torch_tensor *torch_le(const torch_tensor *a, const torch_tensor *b)
{
    return binary(a, b, OP_LE, NULL);
}

torch_tensor *torch_gt(const torch_tensor *a, const torch_tensor *b)
{
    return binary(a, b, OP_GT, NULL);
}

torch_tensor *torch_ge(const torch_tensor *a, const torch_tensor *b)
{
    return binary(a, b, OP_GE, NULL);
}

/* --- unary (gelu / silu have in-place kernels) --------------------------- */

static torch_tensor *kuda_unary(const torch_tensor *t, const char *kname)
{
    torch_tensor *c = torch_tensor_contiguous(t);
    if (!c)
        return NULL;
    int64_t n = torch_tensor_numel(t);
    torch_tensor *out = torch_tensor_new(TORCH_F32, TORCH_KUDA,
                                         t->ndim, t->shape);
    torch_dptr dx = 0;
    int nn = (int)n;
    int rc = -1;
    if (!out)
        goto done;
    if (torch_kuda_upload(torch_tensor_data(c), (size_t)n * 4, &dx) != 0)
        goto done;
    void *p[] = { &dx, &nn };
    if (torch_kuda_launch(kname, grid1d(n), BLOCK, p) != 0)
        goto done;
    if (torch_kuda_download(torch_tensor_data(out), dx, (size_t)n * 4) != 0)
        goto done;
    rc = 0;
done:
    torch_kuda_release(dx);
    torch_tensor_release(c);
    if (rc != 0) {
        torch_tensor_release(out);
        return NULL;
    }
    return out;
}

static torch_tensor *unary(const torch_tensor *t, int op, const char *kname)
{
    if (t->dtype != TORCH_F32) {
        torch_set_error("unary ops require float32");
        return NULL;
    }
    if (kname && kuda_ok(t) && kuda_live()) {
        torch_tensor *r = kuda_unary(t, kname);
        if (r)
            return r;
    }
    return torch_cpu_unary(t, op);
}

torch_tensor *torch_neg(const torch_tensor *t)     { return unary(t, UN_NEG, NULL); }
torch_tensor *torch_abs(const torch_tensor *t)     { return unary(t, UN_ABS, NULL); }
torch_tensor *torch_exp(const torch_tensor *t)     { return unary(t, UN_EXP, NULL); }
torch_tensor *torch_log(const torch_tensor *t)     { return unary(t, UN_LOG, NULL); }
torch_tensor *torch_sqrt(const torch_tensor *t)    { return unary(t, UN_SQRT, NULL); }
torch_tensor *torch_tanh(const torch_tensor *t)    { return unary(t, UN_TANH, NULL); }
torch_tensor *torch_sigmoid(const torch_tensor *t) { return unary(t, UN_SIGMOID, NULL); }
torch_tensor *torch_relu(const torch_tensor *t)    { return unary(t, UN_RELU, NULL); }
torch_tensor *torch_gelu(const torch_tensor *t)    { return unary(t, UN_GELU, "gelu"); }
torch_tensor *torch_silu(const torch_tensor *t)    { return unary(t, UN_SILU, "silu"); }

/* --- matmul (gemm / gemv) ------------------------------------------------ */

/* C[M,N] = A[M,K] @ B[K,N] + bias[N]; all contiguous host buffers */
static torch_tensor *kuda_gemm(const float *A, const float *B, const float *bias,
                               int M, int N, int K,
                               int ndim, const int64_t *shape)
{
    torch_tensor *out = torch_tensor_new(TORCH_F32, TORCH_KUDA, ndim, shape);
    torch_dptr da = 0, db = 0, dbias = 0, dc = 0;
    int rc = -1;
    if (!out)
        goto done;
    if (torch_kuda_upload(A, (size_t)M * K * 4, &da) != 0 ||
        torch_kuda_upload(B, (size_t)K * N * 4, &db) != 0 ||
        torch_kuda_alloc((size_t)M * N * 4, &dc) != 0)
        goto done;
    if (bias && torch_kuda_upload(bias, (size_t)N * 4, &dbias) != 0)
        goto done;
    void *p[] = { &da, &db, &dbias, &dc, &M, &N, &K };
    if (torch_kuda_launch("gemm", grid1d((int64_t)M * N), BLOCK, p) != 0)
        goto done;
    if (torch_kuda_download(torch_tensor_data(out), dc,
                            (size_t)M * N * 4) != 0)
        goto done;
    rc = 0;
done:
    torch_kuda_release(da);
    torch_kuda_release(db);
    torch_kuda_release(dbias);
    torch_kuda_release(dc);
    if (rc != 0) {
        torch_tensor_release(out);
        return NULL;
    }
    return out;
}

/* y[N] = W[N,K] @ x[K] + bias[N] */
static torch_tensor *kuda_gemv(const torch_tensor *w_orig,
                               const torch_tensor *wc,
                               const float *x,
                               const torch_tensor *b_orig,
                               const torch_tensor *bc,
                               int N, int K, int ndim, const int64_t *shape)
{
    torch_tensor *out = torch_tensor_new(TORCH_F32, TORCH_KUDA, ndim, shape);
    torch_dptr dw = 0, dx = 0, dbias = 0, dy = 0;
    int w_cached = 0, b_cached = 0;
    size_t wbytes = (size_t)N * K * 4;
    size_t bbytes = (size_t)N * 4;
    int rc = -1;
    if (!out)
        goto done;
    if (pin_input(w_orig, wc, wbytes, &dw, &w_cached) != 0 ||
        torch_kuda_upload(x, (size_t)K * 4, &dx) != 0 ||
        torch_kuda_alloc((size_t)N * 4, &dy) != 0)
        goto done;
    if (bc && pin_input(b_orig, bc, bbytes, &dbias, &b_cached) != 0)
        goto done;
    void *p[] = { &dw, &dx, &dbias, &dy, &N, &K };
    if (torch_kuda_launch("gemv", grid_warps(N, WARP_BLOCK), WARP_BLOCK, p) != 0)
        goto done;
    if (torch_kuda_download(torch_tensor_data(out), dy, (size_t)N * 4) != 0)
        goto done;
    rc = 0;
done:
    unpin_input(wc, wbytes, dw, w_cached);
    torch_kuda_release(dx);
    unpin_input(bc, bbytes, dbias, b_cached);
    torch_kuda_release(dy);
    if (rc != 0) {
        torch_tensor_release(out);
        return NULL;
    }
    return out;
}

torch_tensor *torch_matmul(const torch_tensor *a, const torch_tensor *b)
{
    if (a->dtype != TORCH_F32 || b->dtype != TORCH_F32) {
        torch_set_error("matmul requires float32");
        return NULL;
    }
    if (kuda_ok(a) && kuda_ok(b) && kuda_live()) {
        if (a->ndim == 2 && b->ndim == 2) {
            torch_tensor *ac = torch_tensor_contiguous(a);
            torch_tensor *bc = torch_tensor_contiguous(b);
            if (ac && bc) {
                int M = (int)a->shape[0], K = (int)a->shape[1];
                int N = (int)b->shape[1];
                int64_t shape[2] = { M, N };
                torch_tensor *r = kuda_gemm(torch_tensor_data(ac),
                                            torch_tensor_data(bc), NULL,
                                            M, N, K, 2, shape);
                torch_tensor_release(ac);
                torch_tensor_release(bc);
                if (r)
                    return r;
            } else {
                torch_tensor_release(ac);
                torch_tensor_release(bc);
            }
        } else if (a->ndim == 2 && b->ndim == 1 &&
                   a->shape[1] == b->shape[0]) {
            torch_tensor *ac = torch_tensor_contiguous(a);
            torch_tensor *bc = torch_tensor_contiguous(b);
            if (ac && bc) {
                int M = (int)a->shape[0], K = (int)a->shape[1];
                int64_t shape[1] = { M };
                torch_tensor *r = kuda_gemv(a, ac, torch_tensor_data(bc),
                                            NULL, NULL, M, K, 1, shape);
                torch_tensor_release(ac);
                torch_tensor_release(bc);
                if (r)
                    return r;
            } else {
                torch_tensor_release(ac);
                torch_tensor_release(bc);
            }
        }
        /* batched / 1-D-left cases: CPU fallback */
    }
    return torch_cpu_matmul(a, b);
}

torch_tensor *torch_dot(const torch_tensor *a, const torch_tensor *b)
{
    if (a->ndim != 1 || b->ndim != 1 || a->shape[0] != b->shape[0]) {
        torch_set_error("dot: expects two same-length 1-D tensors");
        return NULL;
    }
    torch_tensor *m = torch_matmul(a, b);
    if (!m)
        return NULL;
    /* matmul(1D,1D) already yields a scalar */
    return m;
}

/* y[M,N] = x[M,K] @ W[N,K]^T with W in raw Q4_K / Q6_K blocks.  The KUDA
 * kernels are gemv-only (one x column per launch), so a multi-row x is
 * served by looping the launch over rows with offset device pointers;
 * the weight blocks are uploaded once.  K must be a multiple of 256. */
static torch_tensor *kuda_quant_linear(const torch_tensor *x,
                                       const torch_tensor *w,
                                       const torch_tensor *bias)
{
    int N = (int)w->shape[0], K = (int)w->shape[1];
    if (K % 256 != 0)
        return NULL;                       /* kernel contract; caller falls back */
    torch_tensor *xc = torch_tensor_contiguous(x);
    if (!xc)
        return NULL;
    int64_t M = torch_tensor_numel(x) / K;
    int64_t shape[TORCH_MAX_DIMS];
    for (int i = 0; i < x->ndim; i++)
        shape[i] = x->shape[i];
    shape[x->ndim - 1] = N;
    torch_tensor *out = torch_tensor_new(TORCH_F32, TORCH_KUDA, x->ndim, shape);
    const char *kname = w->dtype == TORCH_Q4_K ? "q4k_gemv" : "q6k_gemv";
    size_t wbytes = torch_quant_nbytes(w->dtype, (int64_t)N * K);
    torch_dptr dw = 0, dx = 0, dy = 0;
    int w_cached = 0;
    int rc = -1;
    if (!out)
        goto done;
    if (pin_input(w, w, wbytes, &dw, &w_cached) != 0 ||
        torch_kuda_upload(torch_tensor_data(xc), (size_t)M * K * 4, &dx) != 0 ||
        torch_kuda_alloc((size_t)M * N * 4, &dy) != 0)
        goto done;
    {
        /* Q4_K large-vocabulary launches stay within the kernel's tested row
         * range (mirrors llm.c): chunk rows at 65536, offsetting the weight
         * and output device pointers per chunk. */
        int64_t chunk = (w->dtype == TORCH_Q4_K && N > 65536) ? 65536 : N;
        size_t rowbytes = torch_quant_nbytes(w->dtype, K);
        for (int64_t m = 0; m < M; m++) {
            torch_dptr dxm = dx + (torch_dptr)m * K * 4;
            torch_dptr dym = dy + (torch_dptr)m * N * 4;
            for (int64_t row = 0; row < N; row += chunk) {
                int nr = (int)(N - row < chunk ? N - row : chunk);
                torch_dptr dwr = dw + (torch_dptr)row * rowbytes;
                torch_dptr dyr = dym + (torch_dptr)row * 4;
                int grid = grid_warps(nr, WARP_BLOCK);
                void *p[] = { &dwr, &dxm, &dyr, &nr, &K };
                if (torch_kuda_launch_async(kname, grid, WARP_BLOCK, p) != 0)
                    goto done;
            }
        }
    }
    if (torch_kuda_sync() != 0)
        goto done;
    if (torch_kuda_download(torch_tensor_data(out), dy,
                            (size_t)M * N * 4) != 0)
        goto done;
    rc = 0;
done:
    unpin_input(w, wbytes, dw, w_cached);
    torch_kuda_release(dx);
    torch_kuda_release(dy);
    torch_tensor_release(xc);
    if (rc != 0) {
        torch_tensor_release(out);
        return NULL;
    }
    if (bias) {
        torch_tensor *biased = torch_add(out, bias);
        torch_tensor_release(out);
        return biased;
    }
    return out;
}

torch_tensor *torch_linear(const torch_tensor *x, const torch_tensor *w,
                           const torch_tensor *bias)
{
    if (torch_dtype_is_quant(w->dtype)) {
        if (x->dtype != TORCH_F32 || (bias && bias->dtype != TORCH_F32)) {
            torch_set_error("linear: quantized weight needs float32 input");
            return NULL;
        }
        int N = (int)w->shape[0], K = (int)w->shape[1];
        if (w->ndim == 2 && x->ndim >= 1 &&
            x->shape[x->ndim - 1] == K &&
            (!bias || (bias->ndim == 1 && bias->shape[0] == N))) {
            if (x->device == TORCH_KUDA && w->device == TORCH_KUDA &&
                (!bias || bias->device == TORCH_KUDA) && kuda_live()) {
                torch_tensor *r = kuda_quant_linear(x, w, bias);
                if (r)
                    return r;
            }
            /* CPU fallback: expand the blocks, then the fp32 linear */
            torch_tensor *wf = torch_dequantize(w, TORCH_CPU);
            if (!wf)
                return NULL;
            torch_tensor *r = torch_cpu_linear(x, wf, bias);
            torch_tensor_release(wf);
            return r;
        }
        torch_set_error("linear: quantized weight shape mismatch");
        return NULL;
    }
    if (x->dtype != TORCH_F32 || w->dtype != TORCH_F32 ||
        (bias && bias->dtype != TORCH_F32)) {
        torch_set_error("linear requires float32");
        return NULL;
    }
    if (kuda_ok(x) && kuda_ok(w) && (!bias || kuda_ok(bias)) && kuda_live() &&
        w->ndim == 2 && x->ndim >= 1 &&
        x->shape[x->ndim - 1] == w->shape[1] &&
        (!bias || (bias->ndim == 1 && bias->shape[0] == w->shape[0]))) {
        int N = (int)w->shape[0], K = (int)w->shape[1];
        torch_tensor *wc = torch_tensor_contiguous(w);
        torch_tensor *xc = torch_tensor_contiguous(x);
        torch_tensor *bc = bias ? torch_tensor_contiguous(bias) : NULL;
        torch_tensor *r = NULL;
        if (wc && xc && (!bias || bc)) {
            const float *B = bc ? (const float *)torch_tensor_data(bc) : NULL;
            if (x->ndim == 1) {
                int64_t shape[1] = { N };
                r = kuda_gemv(w, wc, torch_tensor_data(xc),
                              bias, bc, N, K, 1, shape);
            } else if (x->ndim == 2 && x->shape[0] == 1) {
                /* Single-token decode [1, K]: skip host weight transpose and
                 * run warp-per-row gemv directly on the cached weight. */
                int64_t shape[2] = { 1, N };
                r = kuda_gemv(w, wc, torch_tensor_data(xc),
                              bias, bc, N, K, 2, shape);
            } else if (x->ndim == 2) {
                /* gemm wants B[K,N]; transpose the [N,K] weight on host */
                int M = (int)x->shape[0];
                float *wt = malloc((size_t)K * N * 4);
                if (wt) {
                    const float *W = torch_tensor_data(wc);
                    for (int n = 0; n < N; n++)
                        for (int k = 0; k < K; k++)
                            wt[k * N + n] = W[n * K + k];
                    int64_t shape[2] = { M, N };
                    r = kuda_gemm(torch_tensor_data(xc), wt, B, M, N, K,
                                  2, shape);
                    free(wt);
                }
            }
            /* >2-D input: CPU fallback */
        }
        torch_tensor_release(wc);
        torch_tensor_release(xc);
        torch_tensor_release(bc);
        if (r)
            return r;
    }
    return torch_cpu_linear(x, w, bias);
}

/* --- reductions ---------------------------------------------------------- */

static torch_tensor *reduce(const torch_tensor *t, int dim, int keepdim,
                            int op)
{
    if (torch_dtype_is_quant(t->dtype)) {
        torch_set_error("reductions reject quantized weights");
        return NULL;
    }
    return torch_cpu_reduce(t, dim, keepdim, op);
}

torch_tensor *torch_sum(const torch_tensor *t, int dim, int keepdim)
{
    return reduce(t, dim, keepdim, RED_SUM);
}

torch_tensor *torch_mean(const torch_tensor *t, int dim, int keepdim)
{
    return reduce(t, dim, keepdim, RED_MEAN);
}

torch_tensor *torch_max(const torch_tensor *t, int dim, int keepdim)
{
    return reduce(t, dim, keepdim, RED_MAX);
}

torch_tensor *torch_min(const torch_tensor *t, int dim, int keepdim)
{
    return reduce(t, dim, keepdim, RED_MIN);
}

torch_tensor *torch_argmax(const torch_tensor *t, int dim, int keepdim)
{
    if (torch_dtype_is_quant(t->dtype)) {
        torch_set_error("reductions reject quantized weights");
        return NULL;
    }
    /* whole-tensor argmax on KUDA: read back 4 bytes instead of the vector */
    if (dim < 0 && kuda_ok(t) && kuda_live()) {
        torch_tensor *c = torch_tensor_contiguous(t);
        if (c) {
            int64_t n = torch_tensor_numel(t);
            int nn = (int)n;
            torch_dptr dx = 0, dout = 0;
            int idx = 0;
            int ok = 0;
            if (torch_kuda_upload(torch_tensor_data(c), (size_t)n * 4, &dx) == 0 &&
                torch_kuda_alloc(4, &dout) == 0) {
                void *p[] = { &dx, &nn, &dout };
                if (torch_kuda_launch("argmax_f32", 1, 1024, p) == 0 &&
                    torch_kuda_download(&idx, dout, 4) == 0)
                    ok = 1;
            }
            torch_kuda_release(dx);
            torch_kuda_release(dout);
            torch_tensor_release(c);
            if (ok) {
                int64_t shape[TORCH_MAX_DIMS];
                int nd = 0;
                if (keepdim)
                    for (int i = 0; i < t->ndim; i++)
                        shape[nd++] = 1;
                torch_tensor *out = torch_tensor_new(TORCH_I64, TORCH_KUDA,
                                                     nd, shape);
                if (out) {
                    ((int64_t *)torch_tensor_data(out))[0] = idx;
                    return out;
                }
            }
        }
    }
    return torch_cpu_reduce(t, dim, keepdim, RED_ARGMAX);
}

/* --- softmax / norms ----------------------------------------------------- */

torch_tensor *torch_softmax(const torch_tensor *t, int dim)
{
    if (t->dtype != TORCH_F32) {
        torch_set_error("softmax requires float32");
        return NULL;
    }
    int d = dim < 0 ? dim + t->ndim : dim;
    if (kuda_ok(t) && kuda_live() && t->ndim > 0 && d == t->ndim - 1) {
        torch_tensor *c = torch_tensor_contiguous(t);
        if (c) {
            int64_t cols = t->shape[d];
            int64_t rows = cols ? torch_tensor_numel(t) / cols : 0;
            int r = (int)rows, cc = (int)cols;
            torch_tensor *out = torch_tensor_new(TORCH_F32, TORCH_KUDA,
                                                 t->ndim, t->shape);
            torch_dptr dx = 0, dy = 0;
            int ok = 0;
            if (out && rows > 0 && cols > 0 &&
                torch_kuda_upload(torch_tensor_data(c),
                                  (size_t)rows * cols * 4, &dx) == 0 &&
                torch_kuda_alloc((size_t)rows * cols * 4, &dy) == 0) {
                void *p[] = { &dx, &dy, &r, &cc };
                int gx = rows <= MAX_GRID_X ? r : grid1d(rows);
                int bx = rows <= MAX_GRID_X ? ROW_BLOCK : BLOCK;
                if (torch_kuda_launch("softmax", gx, bx, p) == 0 &&
                    torch_kuda_download(torch_tensor_data(out), dy,
                                        (size_t)rows * cols * 4) == 0)
                    ok = 1;
            }
            torch_kuda_release(dx);
            torch_kuda_release(dy);
            torch_tensor_release(c);
            if (ok)
                return out;
            torch_tensor_release(out);
        }
    }
    return torch_cpu_softmax(t, dim);
}

torch_tensor *torch_layer_norm(const torch_tensor *t, int64_t cols,
                               const torch_tensor *gamma,
                               const torch_tensor *beta, double eps)
{
    if (t->dtype != TORCH_F32) {
        torch_set_error("layer_norm requires float32");
        return NULL;
    }
    /* the kernel dereferences gamma/beta unconditionally: both required */
    if (kuda_ok(t) && gamma && beta && kuda_ok(gamma) && kuda_ok(beta) &&
        kuda_live() && cols > 0 && torch_tensor_numel(t) % cols == 0 &&
        torch_tensor_numel(gamma) == cols && torch_tensor_numel(beta) == cols) {
        torch_tensor *xc = torch_tensor_contiguous(t);
        torch_tensor *gc = torch_tensor_contiguous(gamma);
        torch_tensor *bc = torch_tensor_contiguous(beta);
        torch_tensor *out = NULL;
        if (xc && gc && bc) {
            int64_t rows = torch_tensor_numel(t) / cols;
            int r = (int)rows, cc = (int)cols;
            float e = (float)eps;
            size_t pbytes = (size_t)cols * 4;
            out = torch_tensor_new(TORCH_F32, TORCH_KUDA, t->ndim, t->shape);
            torch_dptr dx = 0, dg = 0, db = 0, dy = 0;
            int g_cached = 0, b_cached = 0;
            int ok = 0;
            if (out && rows > 0 &&
                torch_kuda_upload(torch_tensor_data(xc),
                                  (size_t)rows * cols * 4, &dx) == 0 &&
                pin_input(gamma, gc, pbytes, &dg, &g_cached) == 0 &&
                pin_input(beta, bc, pbytes, &db, &b_cached) == 0 &&
                torch_kuda_alloc((size_t)rows * cols * 4, &dy) == 0) {
                void *p[] = { &dx, &dg, &db, &dy, &r, &cc, &e };
                int gx = rows <= MAX_GRID_X ? r : grid1d(rows);
                int bx = rows <= MAX_GRID_X ? ROW_BLOCK : BLOCK;
                if (torch_kuda_launch("layernorm", gx, bx, p) == 0 &&
                    torch_kuda_download(torch_tensor_data(out), dy,
                                        (size_t)rows * cols * 4) == 0)
                    ok = 1;
            }
            torch_kuda_release(dx);
            unpin_input(gc, pbytes, dg, g_cached);
            unpin_input(bc, pbytes, db, b_cached);
            torch_kuda_release(dy);
            if (!ok) {
                torch_tensor_release(out);
                out = NULL;
            }
        }
        torch_tensor_release(xc);
        torch_tensor_release(gc);
        torch_tensor_release(bc);
        if (out)
            return out;
    }
    return torch_cpu_layer_norm(t, cols, gamma, beta, eps);
}

torch_tensor *torch_rms_norm(const torch_tensor *t, const torch_tensor *gamma,
                             double eps)
{
    if (t->dtype != TORCH_F32) {
        torch_set_error("rms_norm requires float32");
        return NULL;
    }
    if (kuda_ok(t) && kuda_ok(gamma) && kuda_live() &&
        gamma->ndim == 1 && t->ndim >= 1 &&
        gamma->shape[0] == t->shape[t->ndim - 1]) {
        torch_tensor *xc = torch_tensor_contiguous(t);
        torch_tensor *gc = torch_tensor_contiguous(gamma);
        torch_tensor *out = NULL;
        if (xc && gc) {
            int64_t cols = gamma->shape[0];
            int64_t rows = cols ? torch_tensor_numel(t) / cols : 0;
            int r = (int)rows, cc = (int)cols;
            float e = (float)eps;
            size_t gbytes = (size_t)cols * 4;
            out = torch_tensor_new(TORCH_F32, TORCH_KUDA, t->ndim, t->shape);
            torch_dptr dx = 0, dg = 0, dy = 0;
            int g_cached = 0;
            int ok = 0;
            if (out && rows > 0 && cols > 0 &&
                torch_kuda_upload(torch_tensor_data(xc),
                                  (size_t)rows * cols * 4, &dx) == 0 &&
                pin_input(gamma, gc, gbytes, &dg, &g_cached) == 0 &&
                torch_kuda_alloc((size_t)rows * cols * 4, &dy) == 0) {
                void *p[] = { &dx, &dg, &dy, &r, &cc, &e };
                int gx = rows <= MAX_GRID_X ? r : grid1d(rows);
                int bx = rows <= MAX_GRID_X ? RMS_BLOCK : BLOCK;
                if (torch_kuda_launch("rmsnorm", gx, bx, p) == 0 &&
                    torch_kuda_download(torch_tensor_data(out), dy,
                                        (size_t)rows * cols * 4) == 0)
                    ok = 1;
            }
            torch_kuda_release(dx);
            unpin_input(gc, gbytes, dg, g_cached);
            torch_kuda_release(dy);
            if (!ok) {
                torch_tensor_release(out);
                out = NULL;
            }
        }
        torch_tensor_release(xc);
        torch_tensor_release(gc);
        if (out)
            return out;
    }
    return torch_cpu_rms_norm(t, gamma, eps);
}