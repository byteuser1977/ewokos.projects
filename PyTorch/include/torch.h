/*
 * torch.h - C API of the EwokOS PyTorch-compatible subset (projects/PyTorch).
 *
 * Inference-first tensor library: float32 compute + int64 indices, CPU
 * implementation for every op, KUDA dispatch for the ops the built-in
 * operator set covers (gemm/gemv/vec_add/vec_mul/softmax/layernorm/rmsnorm/
 * gelu/silu/argmax_f32).  Anything else on a KUDA tensor runs on the CPU
 * against the host master copy (documented hybrid, never silent).
 *
 * Weights-only quantized dtypes TORCH_Q4_K / TORCH_Q6_K hold raw ggml
 * super-blocks (256 weights per 144 / 210 bytes) in row-major [N, K]
 * shape.  They are opaque: only torch_linear (KUDA q4k_gemv / q6k_gemv,
 * K must be a multiple of 256) and torch_dequantize consume them; every
 * elementwise / reduction / in-place op rejects them.  .to(device) only
 * retags the host blob, .to(float32) / torch_dequantize expands to fp32.
 *
 * Storage model: by default every tensor keeps its data in host memory
 * (host master); `device` selects where ops execute.  A KUDA op uploads
 * contiguous inputs, launches, and downloads the result.  .to(device)
 * therefore only retags + copies.  A storage may instead be device-only
 * (data == NULL, dptr != 0): the canonical bytes live in KUDA device memory
 * and never occupy the host heap.  Large quantized weights use this so a
 * model is bounded by device memory, not the (small) x86 user heap.
 *
 * Single-threaded by contract (KUDA contexts are process-level and the
 * library is not thread safe).  Errors: ops return NULL / -1 and set a
 * static message readable via torch_last_error().
 */
#ifndef TORCH_H
#define TORCH_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TORCH_MAX_DIMS 8

typedef enum {
    TORCH_F32 = 0, TORCH_I64 = 1, TORCH_Q4_K = 2, TORCH_Q6_K = 3
} torch_dtype;
typedef enum { TORCH_CPU = 0, TORCH_KUDA = 1 } torch_device;

/* Opaque device pointer (CUdeviceptr) so this header stays KUDA-free. */
typedef unsigned long long torch_dptr;

typedef struct torch_storage {
    void *data;
    size_t nbytes;
    int refcount;
    void (*release)(void *owner);   /* optional external-owner hook */
    void *owner;
    torch_dptr dptr;                /* !=0: device-only, data==NULL */
} torch_storage;

typedef struct torch_tensor {
    torch_dtype dtype;
    torch_device device;
    int ndim;
    int64_t shape[TORCH_MAX_DIMS];
    int64_t strides[TORCH_MAX_DIMS]; /* element units */
    int64_t offset;                  /* element units into storage */
    torch_storage *storage;
    int refcount;
} torch_tensor;

const char *torch_last_error(void);
void torch_set_error(const char *fmt, ...);
size_t torch_dtype_size(torch_dtype dt);

/* weights-only quantized dtypes (raw ggml blocks, opaque to element ops) */
int torch_dtype_is_quant(torch_dtype dt);
size_t torch_quant_nbytes(torch_dtype dt, int64_t n); /* raw block bytes */
/* dequantize one row (cols elements, cols%256==0) from raw blocks to fp32 */
void torch_quant_dequantize_row(torch_dtype dt, const uint8_t *raw,
                                float *out, int64_t cols);
/* expand a quantized weight to a fresh fp32 tensor on dev (same shape) */
torch_tensor *torch_dequantize(const torch_tensor *t, torch_device dev);

/* lifecycle */
torch_tensor *torch_tensor_new(torch_dtype dt, torch_device dev,
                               int ndim, const int64_t *shape);
torch_tensor *torch_tensor_view(torch_dtype dt, torch_device dev,
                                int ndim, const int64_t *shape,
                                const int64_t *strides, int64_t offset,
                                torch_storage *storage);
void torch_tensor_retain(torch_tensor *t);
void torch_tensor_release(torch_tensor *t);
torch_tensor *torch_tensor_clone(const torch_tensor *t);
torch_tensor *torch_tensor_contiguous(const torch_tensor *t);
torch_tensor *torch_tensor_to(const torch_tensor *t, torch_device dev);
int64_t torch_tensor_numel(const torch_tensor *t);
int torch_tensor_is_contiguous(const torch_tensor *t);
void *torch_tensor_data(const torch_tensor *t); /* host master copy */
int64_t torch_tensor_flat_offset(const torch_tensor *t, const int64_t *idx);
/* logical flat index (0..numel) -> value as double, stride-aware */
double torch_tensor_get(const torch_tensor *t, int64_t i);

/* factories */
torch_tensor *torch_full(torch_dtype dt, torch_device dev, int ndim,
                         const int64_t *shape, double value);
torch_tensor *torch_zeros(torch_dtype dt, torch_device dev, int ndim,
                          const int64_t *shape);
torch_tensor *torch_ones(torch_dtype dt, torch_device dev, int ndim,
                         const int64_t *shape);
torch_tensor *torch_scalar(torch_dtype dt, torch_device dev, double value);
torch_tensor *torch_arange(torch_device dev, double start, double end,
                           double step);
torch_tensor *torch_randn(torch_device dev, int ndim, const int64_t *shape);
void torch_manual_seed(uint64_t seed);
/* wrap external memory (e.g. a Python buffer); release/owner may be NULL */
torch_tensor *torch_from_blob(torch_dtype dt, torch_device dev, int ndim,
                              const int64_t *shape, void *data, size_t nbytes,
                              void (*release)(void *), void *owner);
/* wrap a device-resident buffer (no host copy); storage owns dptr and frees
 * it on release.  nbytes is the logical byte length of the device buffer. */
torch_tensor *torch_from_device(torch_dtype dt, torch_device dev, int ndim,
                                const int64_t *shape, torch_dptr dptr,
                                size_t nbytes);
/* device-only introspection: dptr (0 if host-master) / is-device-only flag */
torch_dptr torch_tensor_dptr(const torch_tensor *t);
int torch_tensor_is_device_only(const torch_tensor *t);

/* shape ops (views when possible) */
torch_tensor *torch_reshape(const torch_tensor *t, int ndim,
                            const int64_t *shape);
torch_tensor *torch_transpose(const torch_tensor *t, int d0, int d1);
torch_tensor *torch_permute(const torch_tensor *t, const int *dims);
torch_tensor *torch_select(const torch_tensor *t, int dim, int64_t index);
torch_tensor *torch_slice(const torch_tensor *t, int dim, int64_t start,
                          int64_t end, int64_t step);
torch_tensor *torch_flatten(const torch_tensor *t, int start, int end);
torch_tensor *torch_cat(torch_tensor *const *ts, int n, int dim);

/* elementwise binary (broadcasting; result device: KUDA wins) */
torch_tensor *torch_add(const torch_tensor *a, const torch_tensor *b);
torch_tensor *torch_sub(const torch_tensor *a, const torch_tensor *b);
torch_tensor *torch_mul(const torch_tensor *a, const torch_tensor *b);
torch_tensor *torch_div(const torch_tensor *a, const torch_tensor *b);
torch_tensor *torch_eq(const torch_tensor *a, const torch_tensor *b);
torch_tensor *torch_ne(const torch_tensor *a, const torch_tensor *b);
torch_tensor *torch_lt(const torch_tensor *a, const torch_tensor *b);
torch_tensor *torch_le(const torch_tensor *a, const torch_tensor *b);
torch_tensor *torch_gt(const torch_tensor *a, const torch_tensor *b);
torch_tensor *torch_ge(const torch_tensor *a, const torch_tensor *b);

/* unary */
torch_tensor *torch_neg(const torch_tensor *t);
torch_tensor *torch_abs(const torch_tensor *t);
torch_tensor *torch_exp(const torch_tensor *t);
torch_tensor *torch_log(const torch_tensor *t);
torch_tensor *torch_sqrt(const torch_tensor *t);
torch_tensor *torch_tanh(const torch_tensor *t);
torch_tensor *torch_sigmoid(const torch_tensor *t);
torch_tensor *torch_relu(const torch_tensor *t);
torch_tensor *torch_gelu(const torch_tensor *t); /* tanh approximation */
torch_tensor *torch_silu(const torch_tensor *t);

/* linalg */
torch_tensor *torch_matmul(const torch_tensor *a, const torch_tensor *b);
torch_tensor *torch_dot(const torch_tensor *a, const torch_tensor *b);
/* x[..., K] @ w[N, K]^T + bias[N] (bias may be NULL) */
torch_tensor *torch_linear(const torch_tensor *x, const torch_tensor *w,
                           const torch_tensor *bias);

/* reductions: dim < 0 reduces everything; keepdim keeps reduced dims as 1 */
torch_tensor *torch_sum(const torch_tensor *t, int dim, int keepdim);
torch_tensor *torch_mean(const torch_tensor *t, int dim, int keepdim);
torch_tensor *torch_max(const torch_tensor *t, int dim, int keepdim);
torch_tensor *torch_min(const torch_tensor *t, int dim, int keepdim);
torch_tensor *torch_argmax(const torch_tensor *t, int dim, int keepdim);

/* nn */
torch_tensor *torch_softmax(const torch_tensor *t, int dim);
torch_tensor *torch_layer_norm(const torch_tensor *t, int64_t cols,
                               const torch_tensor *gamma,
                               const torch_tensor *beta, double eps);
torch_tensor *torch_rms_norm(const torch_tensor *t, const torch_tensor *gamma,
                             double eps);

/* in-place */
int torch_fill_(torch_tensor *t, double value);
int torch_zero_(torch_tensor *t);
int torch_copy_(torch_tensor *dst, const torch_tensor *src);

/* KUDA device introspection */
int torch_kuda_available(void);          /* 1 yes, 0 no */
const char *torch_kuda_device_name(void);

/* KUDA op plumbing (kuda_dev.c); dispatch.c is the only consumer */
int torch_kuda_ready(void);              /* 0 ok, -1 error (message set) */
int torch_kuda_alloc(size_t bytes, torch_dptr *out);
int torch_kuda_upload(const void *host, size_t bytes, torch_dptr *out);
/* upload into an existing device buffer at a byte offset (chunked load) */
int torch_kuda_upload_at(torch_dptr d, size_t off, const void *host,
                         size_t bytes);
int torch_kuda_download(void *host, torch_dptr d, size_t bytes);
/* device->device bulk copy and byte fill (device-resident KV pools) */
int torch_kuda_copy_dtod(torch_dptr dst, torch_dptr src, size_t bytes);
int torch_kuda_memset(torch_dptr d, unsigned char value, size_t bytes);
void torch_kuda_release(torch_dptr d);
int torch_kuda_launch(const char *kernel, int gridx, int blockx,
                      void **params);

#ifdef __cplusplus
}
#endif

#endif /* TORCH_H */