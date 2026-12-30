/*
 * rms_add.cu - y = r + gamma * x / sqrt(mean(x^2) + eps), per row.
 * Alias-safe for y == r and/or y == x: the row sum of squares is completed
 * before any output write, and each output element reads r[i]/x[i] before
 * writing y[i].  Single source: nvcc -arch=sm_87 -cubin (GPU) or
 * cc -x c -DKUDA_SIM (sim).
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
__global__ void rms_add(const float *x, const float *gamma, const float *r,
                        float *y, int rows, int cols, float eps)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const float *xr = x + (size_t)row * cols;
    const float *rr = r + (size_t)row * cols;
    float *yr = y + (size_t)row * cols;
    float ss = 0.0f;
    for (int j = 0; j < cols; j++)
        ss += xr[j] * xr[j];
    float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    for (int j = 0; j < cols; j++)
        yr[j] = rr[j] + gamma[j] * xr[j] * inv;
}
#elif defined(KUDACC_M4)
/* Apple9 compute subset declines shared memory / warp shuffle, so reduce
 * serially: one thread walks a whole row (sum-of-squares, then residual +
 * normalize).  Grid-stride over rows so any 1D launch covers every row.
 * Per-row FP order matches the KUDA_SIM reference. */
__global__ void rms_add(const float *x, const float *gamma, const float *r,
                        float *y, int rows, int cols, float eps)
{
    int stride = gridDim.x * blockDim.x;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += stride) {
        const float *xr = x + (size_t)row * cols;
        const float *rr = r + (size_t)row * cols;
        float *yr = y + (size_t)row * cols;
        float ss = 0.0f;
        for (int j = 0; j < cols; j++)
            ss += xr[j] * xr[j];
        float inv = 1.0f / sqrtf(ss / (float)cols + eps);
        for (int j = 0; j < cols; j++)
            yr[j] = rr[j] + gamma[j] * xr[j] * inv;
    }
}
#else
__device__ __forceinline__ float rms_add_block_sum(float v, float *red)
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

__global__ void rms_add(const float *x, const float *gamma, const float *r,
                        float *y, int rows, int cols, float eps)
{
    if (gridDim.x != rows) {
        int row = blockIdx.x * blockDim.x + threadIdx.x;
        if (row >= rows)
            return;
        const float *xr = x + (size_t)row * cols;
        const float *rr = r + (size_t)row * cols;
        float *yr = y + (size_t)row * cols;
        float ss = 0.0f;
        for (int j = 0; j < cols; j++)
            ss += xr[j] * xr[j];
        float inv = 1.0f / sqrtf(ss / (float)cols + eps);
        for (int j = 0; j < cols; j++)
            yr[j] = rr[j] + gamma[j] * xr[j] * inv;
        return;
    }
    int row = blockIdx.x;
    const float *xr = x + (size_t)row * cols;
    const float *rr = r + (size_t)row * cols;
    float *yr = y + (size_t)row * cols;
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
        float inv = rsqrtf(rms_add_block_sum(ss, red) / (float)cols + eps);
        float g[5], a[5];
        #pragma unroll
        for (int i = 0; i < 5; i++) {
            int j = tid + i * 512;
            g[i] = gamma[j];
            a[i] = rr[j];
        }
        #pragma unroll
        for (int i = 0; i < 5; i++)
            yr[tid + i * 512] = a[i] + g[i] * v[i] * inv;
        return;
    }
    if (blockDim.x >= 256) {
        float ss = 0.0f;
        for (int j = tid; j < cols; j += blockDim.x) {
            float v = xr[j];
            ss += v * v;
        }
        float inv = rsqrtf(rms_add_block_sum(ss, red) / (float)cols + eps);
        for (int j = tid; j < cols; j += blockDim.x)
            yr[j] = rr[j] + gamma[j] * xr[j] * inv;
        return;
    }
#endif
    float ss = 0.0f;
    for (int j = tid; j < cols; j += blockDim.x) {
        float v = xr[j];
        ss += v * v;
    }
    float inv = rsqrtf(rms_add_block_sum(ss, red) / (float)cols + eps);
    for (int j = tid; j < cols; j += blockDim.x)
        yr[j] = rr[j] + gamma[j] * xr[j] * inv;
}
#endif

#ifdef __cplusplus
}
#endif