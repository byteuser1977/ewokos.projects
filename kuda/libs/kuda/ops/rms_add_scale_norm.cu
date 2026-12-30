/*
 * rms_add_scale_norm.cu - y = (r + gamma * rmsnorm(x)) * s[0];
 *                         y2 = rmsnorm(y) * g2.   Per row, three passes.
 * Alias-safe for y == r and y2 == x: pass 1 reads all of x before pass 3
 * writes y2; pass 2 reads r[i]/x[i] before writing y[i]; pass 3 reads y
 * after the pass-2 block reduction barrier.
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

#ifdef KUDA_SIM
__global__ void rms_add_scale_norm(const float *x, const float *gamma,
                                   const float *r, const float *s, float *y,
                                   const float *g2, float *y2,
                                   int rows, int cols, float eps)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const float *xr = x + (size_t)row * cols;
    const float *rr = r + (size_t)row * cols;
    float *yr = y + (size_t)row * cols;
    float *y2r = y2 + (size_t)row * cols;
    float ss = 0.0f;
    for (int j = 0; j < cols; j++)
        ss += xr[j] * xr[j];
    float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    float sc = s[0];
    float ss2 = 0.0f;
    for (int j = 0; j < cols; j++) {
        float w = (rr[j] + gamma[j] * xr[j] * inv) * sc;
        yr[j] = w;
        ss2 += w * w;
    }
    float inv2 = 1.0f / sqrtf(ss2 / (float)cols + eps);
    for (int j = 0; j < cols; j++)
        y2r[j] = g2[j] * yr[j] * inv2;
}
#elif defined(KUDACC_M4)
/* Apple9 compute subset declines shared memory / warp shuffle, so reduce
 * serially: one thread walks a whole row across the three passes.  Grid-stride
 * over rows so any 1D launch covers every row.  Per-row FP order and the
 * alias-safe pass sequence match the KUDA_SIM reference (pass 1 reads all of x
 * before pass 3 writes y2; pass 2 reads r/x before writing y). */
__global__ void rms_add_scale_norm(const float *x, const float *gamma,
                                   const float *r, const float *s, float *y,
                                   const float *g2, float *y2,
                                   int rows, int cols, float eps)
{
    int stride = gridDim.x * blockDim.x;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += stride) {
        const float *xr = x + (size_t)row * cols;
        const float *rr = r + (size_t)row * cols;
        float *yr = y + (size_t)row * cols;
        float *y2r = y2 + (size_t)row * cols;
        float ss = 0.0f;
        for (int j = 0; j < cols; j++)
            ss += xr[j] * xr[j];
        float inv = 1.0f / sqrtf(ss / (float)cols + eps);
        float sc = s[0];
        float ss2 = 0.0f;
        for (int j = 0; j < cols; j++) {
            float w = (rr[j] + gamma[j] * xr[j] * inv) * sc;
            yr[j] = w;
            ss2 += w * w;
        }
        float inv2 = 1.0f / sqrtf(ss2 / (float)cols + eps);
        for (int j = 0; j < cols; j++)
            y2r[j] = g2[j] * yr[j] * inv2;
    }
}
#else
__device__ __forceinline__ float rasn_block_sum(float v, float *red)
{
    __syncthreads();
    for (int o = 16; o; o >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, o);
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0)
        red[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        v = (lane < nw) ? red[lane] : 0.0f;
        for (int o = 16; o; o >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0)
            red[0] = v;
    }
    __syncthreads();
    return red[0];
}

__global__ void rms_add_scale_norm(const float *x, const float *gamma,
                                   const float *r, const float *s, float *y,
                                   const float *g2, float *y2,
                                   int rows, int cols, float eps)
{
    if (gridDim.x != rows) {
        int row = blockIdx.x * blockDim.x + threadIdx.x;
        if (row >= rows)
            return;
        const float *xr = x + (size_t)row * cols;
        const float *rr = r + (size_t)row * cols;
        float *yr = y + (size_t)row * cols;
        float *y2r = y2 + (size_t)row * cols;
        float ss = 0.0f;
        for (int j = 0; j < cols; j++)
            ss += xr[j] * xr[j];
        float inv = 1.0f / sqrtf(ss / (float)cols + eps);
        float sc = s[0];
        float ss2 = 0.0f;
        for (int j = 0; j < cols; j++) {
            float w = (rr[j] + gamma[j] * xr[j] * inv) * sc;
            yr[j] = w;
            ss2 += w * w;
        }
        float inv2 = 1.0f / sqrtf(ss2 / (float)cols + eps);
        for (int j = 0; j < cols; j++)
            y2r[j] = g2[j] * yr[j] * inv2;
        return;
    }
    int row = blockIdx.x;
    const float *xr = x + (size_t)row * cols;
    const float *rr = r + (size_t)row * cols;
    float *yr = y + (size_t)row * cols;
    float *y2r = y2 + (size_t)row * cols;
    int tid = threadIdx.x;
    __shared__ float red[32];
#if !defined(KUDACC_PORTABLE) && !defined(KUDACC_QC) && !defined(KUDACC_RV)
    if (blockDim.x == 512 && cols == 2560) {
        float v[5];
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 5; i++)
            v[i] = xr[tid + i * 512];
        #pragma unroll
        for (int i = 0; i < 5; i++)
            ss += v[i] * v[i];
        float inv = rsqrtf(rasn_block_sum(ss, red) / (float)cols + eps);
        float sc = s[0], ss2 = 0.0f;
        float g[5], a[5];
        #pragma unroll
        for (int i = 0; i < 5; i++) {
            int j = tid + i * 512;
            g[i] = gamma[j];
            a[i] = rr[j];
        }
        #pragma unroll
        for (int i = 0; i < 5; i++) {
            float w = (a[i] + g[i] * v[i] * inv) * sc;
            v[i] = w;
            ss2 += w * w;
            yr[tid + i * 512] = w;
        }
        float inv2 = rsqrtf(rasn_block_sum(ss2, red) / (float)cols + eps);
        #pragma unroll
        for (int i = 0; i < 5; i++)
            g[i] = g2[tid + i * 512];
        #pragma unroll
        for (int i = 0; i < 5; i++)
            y2r[tid + i * 512] = g[i] * v[i] * inv2;
        return;
    }
    if (blockDim.x >= 256) {
        float ss = 0.0f;
        for (int j = tid; j < cols; j += blockDim.x) {
            float v = xr[j];
            ss += v * v;
        }
        float inv = rsqrtf(rasn_block_sum(ss, red) / (float)cols + eps);
        float sc = s[0], ss2 = 0.0f;
        for (int j = tid; j < cols; j += blockDim.x) {
            float w = (rr[j] + gamma[j] * xr[j] * inv) * sc;
            yr[j] = w;
            ss2 += w * w;
        }
        float inv2 = rsqrtf(rasn_block_sum(ss2, red) / (float)cols + eps);
        for (int j = tid; j < cols; j += blockDim.x)
            y2r[j] = g2[j] * yr[j] * inv2;
        return;
    }
#endif
    float ss = 0.0f;
    for (int j = tid; j < cols; j += blockDim.x) {
        float v = xr[j];
        ss += v * v;
    }
    float inv = rsqrtf(rasn_block_sum(ss, red) / (float)cols + eps);
    float sc = s[0];
    float ss2 = 0.0f;
    for (int j = tid; j < cols; j += blockDim.x) {
        float w = (rr[j] + gamma[j] * xr[j] * inv) * sc;
        yr[j] = w;
        ss2 += w * w;
    }
    float inv2 = rsqrtf(rasn_block_sum(ss2, red) / (float)cols + eps);
    for (int j = tid; j < cols; j += blockDim.x)
        y2r[j] = g2[j] * yr[j] * inv2;
}
#endif

#ifdef __cplusplus
}
#endif