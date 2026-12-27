/*
 * torch_internal.h - CPU implementations consumed by dispatch.c.
 * Not installed; only the libtorch sources include this.
 */
#ifndef TORCH_INTERNAL_H
#define TORCH_INTERNAL_H

#include "torch.h"

enum {
    OP_ADD, OP_SUB, OP_MUL, OP_DIV,
    OP_EQ, OP_NE, OP_LT, OP_LE, OP_GT, OP_GE
};

enum {
    UN_NEG, UN_ABS, UN_EXP, UN_LOG, UN_SQRT, UN_TANH, UN_SIGMOID,
    UN_RELU, UN_GELU, UN_SILU
};

enum { RED_SUM, RED_MEAN, RED_MAX, RED_MIN, RED_ARGMAX };

torch_tensor *torch_cpu_binary(const torch_tensor *a, const torch_tensor *b,
                               int op);
torch_tensor *torch_cpu_unary(const torch_tensor *t, int op);
torch_tensor *torch_cpu_matmul(const torch_tensor *a, const torch_tensor *b);
torch_tensor *torch_cpu_linear(const torch_tensor *x, const torch_tensor *w,
                               const torch_tensor *bias);
torch_tensor *torch_cpu_reduce(const torch_tensor *t, int dim, int keepdim,
                               int op);
torch_tensor *torch_cpu_softmax(const torch_tensor *t, int dim);
torch_tensor *torch_cpu_layer_norm(const torch_tensor *t, int64_t cols,
                                   const torch_tensor *gamma,
                                   const torch_tensor *beta, double eps);
torch_tensor *torch_cpu_rms_norm(const torch_tensor *t,
                                 const torch_tensor *gamma, double eps);

/* read one element as double (dtype-aware) */
double torch_get_elem(const torch_tensor *t, int64_t off);

/* device-resident read-only buffer cache and stream helpers (kuda_dev.c) */
int  torch_kuda_cache_pin(const torch_storage *s, const void *host,
                          size_t bytes, torch_dptr *out, int *cached_out);
void torch_kuda_cache_unpin(const torch_storage *s, const void *host,
                            size_t bytes, torch_dptr d, int cached);
void torch_kuda_cache_invalidate(const torch_storage *s);
void torch_kuda_cache_clear(void);
void torch_kuda_cache_stats(unsigned long long *hits,
                            unsigned long long *misses,
                            unsigned long long *evictions,
                            unsigned long long *entries);

int  torch_kuda_launch_async(const char *kernel, int gridx, int blockx,
                             void **params);
int  torch_kuda_sync(void);
void torch_kuda_last_launch(const char **kernel, int *gridx, int *blockx);

#endif /* TORCH_INTERNAL_H */