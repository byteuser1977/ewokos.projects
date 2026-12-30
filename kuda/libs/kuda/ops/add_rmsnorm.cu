/*
 * add_rmsnorm.cu - residual add fused with the RMS norm that always follows
 * it in a pre-norm transformer block, for one row (decode):
 *     s = a + b;   y = gamma * s / sqrt(mean(s^2) + eps)
 * s may alias a or b (pass 2 reads s after the block barrier); y must not
 * alias s.  Launch one block (the kernel reduces over the block; further
 * blocks return at once).
 * add_rmsnorm_rows is the same operator for T rows in one launch, one block
 * per row (blockIdx.x is the row).
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(KUDA_SIM) || defined(KUDACC_M4)
/* Serial per-block reduction (thread 0 walks the row).  Apple9 compute subset
 * (KUDACC_M4) declines shared memory / warp shuffle, so reuse the SIM body:
 * add_rmsnorm runs one block; add_rmsnorm_rows one block per row (blockIdx.x).
 * FP order matches the KUDA_SIM reference. */
__global__ void add_rmsnorm(const float *a, const float *b, float *s,
                            const float *gamma, float *y, int cols, float eps)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    float ss = 0.0f;
    for (int j = 0; j < cols; j++) {
        s[j] = a[j] + b[j];
        ss += s[j] * s[j];
    }
    float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    for (int j = 0; j < cols; j++)
        y[j] = gamma[j] * s[j] * inv;
}

/* __launch_bounds__ is a CUDA/kudacc attribute only: the KUDA_SIM host
 * compile must not see it. */
#if defined(KUDA_SIM)
#define ARN_BOUNDS256
#else
#define ARN_BOUNDS256 __launch_bounds__(256)
#endif
__global__ void ARN_BOUNDS256
add_rmsnorm_rows(const float *a, const float *b, float *s,
                 const float *gamma, float *y, int cols,
                 float eps)
{
    /* m4_launch re-derives workgroups as ceil(grid*block / compiled
     * local_size) and this body maps blockIdx.x to the row with no rows
     * parameter to guard against, so the compiled local size MUST equal
     * the callers' block (kllm/llm both launch grid=rows, block=256):
     * __launch_bounds__(256) pins local_size to 256, giving exactly one
     * workgroup per row instead of 2x rows (out-of-bounds rows). */
    int row = blockIdx.x;
    if (threadIdx.x != 0)
        return;
    const float *pa = a + (size_t)row * cols, *pb = b + (size_t)row * cols;
    float *ps = s + (size_t)row * cols, *py = y + (size_t)row * cols;
    float ss = 0.0f;
    for (int j = 0; j < cols; j++) {
        ps[j] = pa[j] + pb[j];
        ss += ps[j] * ps[j];
    }
    float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    for (int j = 0; j < cols; j++)
        py[j] = gamma[j] * ps[j] * inv;
}
#else
#ifdef KUDACC_QC
/* Workgroup-cooperative add+rmsnorm (add_rmsnorm.comp): one 256-thread
 * workgroup, 8-wide strided loads, sequential 16x16 shared reduction.
 * Pass 2 recomputes a+b (not s) and the FP op order matches the .comp
 * exactly, so greedy ids stay bit-identical to the generate.c image. */
__global__ void __launch_bounds__(256) add_rmsnorm(const float *a, const float *b, float *s,
                            const float *gamma, float *y, int cols, float eps)
{
    __shared__ float red[256];
    __shared__ float red2[16];
    if (blockIdx.x != 0)
        return;
    uint32_t li = threadIdx.x;
    uint32_t n = (uint32_t)cols;
    float ss = 0.0f;
    for (uint32_t j = li * 8u; j < n; j += 2048u) {
        if (j + 8u <= n) {
            float v0 = a[j] + b[j], v1 = a[j + 1u] + b[j + 1u];
            float v2 = a[j + 2u] + b[j + 2u], v3 = a[j + 3u] + b[j + 3u];
            float v4 = a[j + 4u] + b[j + 4u], v5 = a[j + 5u] + b[j + 5u];
            float v6 = a[j + 6u] + b[j + 6u], v7 = a[j + 7u] + b[j + 7u];
            s[j] = v0; s[j + 1u] = v1; s[j + 2u] = v2; s[j + 3u] = v3;
            s[j + 4u] = v4; s[j + 5u] = v5; s[j + 6u] = v6; s[j + 7u] = v7;
            ss += ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) +
                  ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));
        } else {
            for (uint32_t i = j; i < n; i++) {
                float v = a[i] + b[i];
                s[i] = v;
                ss += v * v;
            }
        }
    }
    red[li] = ss;
    __syncthreads();
    if (li < 16u) {
        float t = 0.0f;
        for (uint32_t i = 0u; i < 16u; i++)
            t += red[li * 16u + i];
        red2[li] = t;
    }
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t i = 0u; i < 16u; i++)
        tot += red2[i];
    float inv = rsqrtf(tot / (float)cols + eps);
    for (uint32_t j = li * 8u; j < n; j += 2048u) {
        if (j + 8u <= n) {
            y[j] = gamma[j] * (a[j] + b[j]) * inv;
            y[j + 1u] = gamma[j + 1u] * (a[j + 1u] + b[j + 1u]) * inv;
            y[j + 2u] = gamma[j + 2u] * (a[j + 2u] + b[j + 2u]) * inv;
            y[j + 3u] = gamma[j + 3u] * (a[j + 3u] + b[j + 3u]) * inv;
            y[j + 4u] = gamma[j + 4u] * (a[j + 4u] + b[j + 4u]) * inv;
            y[j + 5u] = gamma[j + 5u] * (a[j + 5u] + b[j + 5u]) * inv;
            y[j + 6u] = gamma[j + 6u] * (a[j + 6u] + b[j + 6u]) * inv;
            y[j + 7u] = gamma[j + 7u] * (a[j + 7u] + b[j + 7u]) * inv;
        } else {
            for (uint32_t i = j; i < n; i++)
                y[i] = gamma[i] * (a[i] + b[i]) * inv;
        }
    }
}

/* T rows in one launch: one 256-thread workgroup per row (the _rows.comp
 * form), gain row shared.  Same FP op order as add_rmsnorm above. */
__global__ void __launch_bounds__(256) add_rmsnorm_rows(const float *a, const float *b, float *s,
                                 const float *gamma, float *y, int cols,
                                 float eps)
{
    __shared__ float red[256];
    __shared__ float red2[16];
    uint32_t li = threadIdx.x;
    uint32_t n = (uint32_t)cols;
    uint32_t o = blockIdx.x * n;
    float ss = 0.0f;
    for (uint32_t j = li * 8u; j < n; j += 2048u) {
        if (j + 8u <= n) {
            uint32_t q = o + j;
            float v0 = a[q] + b[q], v1 = a[q + 1u] + b[q + 1u];
            float v2 = a[q + 2u] + b[q + 2u], v3 = a[q + 3u] + b[q + 3u];
            float v4 = a[q + 4u] + b[q + 4u], v5 = a[q + 5u] + b[q + 5u];
            float v6 = a[q + 6u] + b[q + 6u], v7 = a[q + 7u] + b[q + 7u];
            s[q] = v0; s[q + 1u] = v1; s[q + 2u] = v2; s[q + 3u] = v3;
            s[q + 4u] = v4; s[q + 5u] = v5; s[q + 6u] = v6; s[q + 7u] = v7;
            ss += ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) +
                  ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));
        } else {
            for (uint32_t i = j; i < n; i++) {
                float v = a[o + i] + b[o + i];
                s[o + i] = v;
                ss += v * v;
            }
        }
    }
    red[li] = ss;
    __syncthreads();
    if (li < 16u) {
        float t = 0.0f;
        for (uint32_t i = 0u; i < 16u; i++)
            t += red[li * 16u + i];
        red2[li] = t;
    }
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t i = 0u; i < 16u; i++)
        tot += red2[i];
    float inv = rsqrtf(tot / (float)cols + eps);
    for (uint32_t j = li * 8u; j < n; j += 2048u) {
        if (j + 8u <= n) {
            uint32_t q = o + j;
            y[q] = gamma[j] * (a[q] + b[q]) * inv;
            y[q + 1u] = gamma[j + 1u] * (a[q + 1u] + b[q + 1u]) * inv;
            y[q + 2u] = gamma[j + 2u] * (a[q + 2u] + b[q + 2u]) * inv;
            y[q + 3u] = gamma[j + 3u] * (a[q + 3u] + b[q + 3u]) * inv;
            y[q + 4u] = gamma[j + 4u] * (a[q + 4u] + b[q + 4u]) * inv;
            y[q + 5u] = gamma[j + 5u] * (a[q + 5u] + b[q + 5u]) * inv;
            y[q + 6u] = gamma[j + 6u] * (a[q + 6u] + b[q + 6u]) * inv;
            y[q + 7u] = gamma[j + 7u] * (a[q + 7u] + b[q + 7u]) * inv;
        } else {
            for (uint32_t i = j; i < n; i++)
                y[o + i] = gamma[i] * (a[o + i] + b[o + i]) * inv;
        }
    }
}
#else
__global__ void add_rmsnorm(const float *a, const float *b, float *s,
                            const float *gamma, float *y, int cols, float eps)
{
    __shared__ float red[32];
    if (blockIdx.x != 0)
        return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int vec = (cols & 3) == 0 &&
        (((uintptr_t)a | (uintptr_t)b | (uintptr_t)s | (uintptr_t)gamma |
          (uintptr_t)y) & 15) == 0;
    float ss = 0.0f;
    if (vec) {
        const float4 *a4 = (const float4 *)a, *b4 = (const float4 *)b;
        float4 *s4 = (float4 *)s;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 u = a4[j], v = b4[j];
            float4 w = make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w);
            s4[j] = w;
            ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x) {
            float w = a[j] + b[j];
            s[j] = w;
            ss += w * w;
        }
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0)
        red[wid] = ss;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nw; w++)
        tot += red[w];
    float inv = rsqrtf(tot / (float)cols + eps);
    if (vec) {
        const float4 *s4 = (const float4 *)s;
        const float4 *g4 = (const float4 *)gamma;
        float4 *y4 = (float4 *)y;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 w = s4[j], g = g4[j];
            y4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                w.z * inv * g.z, w.w * inv * g.w);
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x)
            y[j] = gamma[j] * s[j] * inv;
    }
}

/* T rows in one launch: one block per row, blockIdx.x is the row. */
__global__ void add_rmsnorm_rows(const float *a, const float *b, float *s,
                                 const float *gamma, float *y, int cols,
                                 float eps)
{
    __shared__ float red[32];
    int row = blockIdx.x;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float *pa = a + (size_t)row * cols, *pb = b + (size_t)row * cols;
    float *ps = s + (size_t)row * cols, *py = y + (size_t)row * cols;
    int vec = (cols & 3) == 0 &&
        (((uintptr_t)pa | (uintptr_t)pb | (uintptr_t)ps | (uintptr_t)gamma |
          (uintptr_t)py) & 15) == 0;
    float ss = 0.0f;
    if (vec) {
        const float4 *a4 = (const float4 *)pa, *b4 = (const float4 *)pb;
        float4 *s4 = (float4 *)ps;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 u = a4[j], v = b4[j];
            float4 w = make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w);
            s4[j] = w;
            ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x) {
            float w = pa[j] + pb[j];
            ps[j] = w;
            ss += w * w;
        }
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0)
        red[wid] = ss;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nw; w++)
        tot += red[w];
    float inv = rsqrtf(tot / (float)cols + eps);
    if (vec) {
        const float4 *s4 = (const float4 *)ps;
        const float4 *g4 = (const float4 *)gamma;
        float4 *y4 = (float4 *)py;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 w = s4[j], g = g4[j];
            y4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                w.z * inv * g.z, w.w * inv * g.w);
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x)
            py[j] = gamma[j] * ps[j] * inv;
    }
}
#endif /* !KUDACC_QC */
#endif /* KUDA_SIM */

#ifdef __cplusplus
}
#endif
