/*
 * layernorm.cu - per-row layer normalization over cols features:
 * y = gamma * (x - mean) / sqrt(var + eps) + beta.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 * GPU: gridDim.x == rows selects block-per-row (float4, single-pass
 * sum/sumsq, warp/block reduction); any other 1D config runs the legacy
 * one-thread-per-row path.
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
__global__ void layernorm(const float *x, const float *gamma, const float *beta,
                          float *y, int rows, int cols, float eps)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const float *xr = x + row * cols;
    float *yr = y + row * cols;

    float mean = 0.0f;
    for (int j = 0; j < cols; j++)
        mean += xr[j];
    mean /= (float)cols;

    float var = 0.0f;
    for (int j = 0; j < cols; j++) {
        float d = xr[j] - mean;
        var += d * d;
    }
    var /= (float)cols;

    float inv = 1.0f / sqrtf(var + eps);
    for (int j = 0; j < cols; j++)
        yr[j] = gamma[j] * (xr[j] - mean) * inv + beta[j];
}
#else
__device__ __forceinline__ float ln_block_sum(float v, float *red)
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

__global__ void layernorm(const float *x, const float *gamma, const float *beta,
                          float *y, int rows, int cols, float eps)
{
    if (gridDim.x != rows) {
        int row = blockIdx.x * blockDim.x + threadIdx.x;
        if (row >= rows)
            return;
        const float *xr = x + (size_t)row * cols;
        float *yr = y + (size_t)row * cols;
        float mean = 0.0f;
        for (int j = 0; j < cols; j++)
            mean += xr[j];
        mean /= (float)cols;
        float var = 0.0f;
        for (int j = 0; j < cols; j++) {
            float d = xr[j] - mean;
            var += d * d;
        }
        var /= (float)cols;
        float inv = 1.0f / sqrtf(var + eps);
        for (int j = 0; j < cols; j++)
            yr[j] = gamma[j] * (xr[j] - mean) * inv + beta[j];
        return;
    }
    int row = blockIdx.x;
    const float *xr = x + (size_t)row * cols;
    float *yr = y + (size_t)row * cols;
    int tid = threadIdx.x;
    __shared__ float red[32];
    int vec = (cols & 3) == 0 &&
        (((uintptr_t)xr | (uintptr_t)yr | (uintptr_t)gamma | (uintptr_t)beta) & 15) == 0;
    float s = 0.0f, sq = 0.0f;
    if (vec) {
        const float4 *x4 = (const float4 *)xr;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 v = x4[j];
            float t = fmaf(1.0f, v.x, v.y);
            t = fmaf(1.0f, v.z, t);
            t = fmaf(1.0f, v.w, t);
            s += t;
            float q = v.y * v.y;
            q = fmaf(v.x, v.x, q);
            q = fmaf(v.z, v.z, q);
            q = fmaf(v.w, v.w, q);
            sq += q;
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x) {
            float v = xr[j];
            s += v;
            sq += v * v;
        }
    }
    float mean = ln_block_sum(s, red) / (float)cols;
    float var = ln_block_sum(sq, red) / (float)cols - mean * mean;
    float inv = rsqrtf(var + eps);
    if (vec) {
        const float4 *x4 = (const float4 *)xr;
        const float4 *g4 = (const float4 *)gamma;
        const float4 *b4 = (const float4 *)beta;
        float4 *y4 = (float4 *)yr;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 v = x4[j], g = g4[j], b = b4[j];
            y4[j] = make_float4(g.x * (v.x - mean) * inv + b.x,
                                g.y * (v.y - mean) * inv + b.y,
                                g.z * (v.z - mean) * inv + b.z,
                                g.w * (v.w - mean) * inv + b.w);
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x)
            yr[j] = gamma[j] * (xr[j] - mean) * inv + beta[j];
    }
}
#endif

#ifdef __cplusplus
}
#endif