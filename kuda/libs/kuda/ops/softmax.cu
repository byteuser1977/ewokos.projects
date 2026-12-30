/*
 * softmax.cu - per-row softmax with max subtraction for numerical stability.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 * GPU: gridDim.x == rows selects block-per-row (block max/sum reductions);
 * any other 1D config runs the legacy one-thread-per-row path.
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
__global__ void softmax(const float *x, float *y, int rows, int cols)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const float *xr = x + row * cols;
    float *yr = y + row * cols;

    float max = xr[0];
    for (int j = 1; j < cols; j++)
        if (xr[j] > max)
            max = xr[j];

    float sum = 0.0f;
    for (int j = 0; j < cols; j++) {
        yr[j] = expf(xr[j] - max);
        sum += yr[j];
    }
    float inv = 1.0f / sum;
    for (int j = 0; j < cols; j++)
        yr[j] *= inv;
}
#else
__device__ __forceinline__ float sm_block_reduce(float v, float *red, int is_max)
{
    __syncthreads();
    for (int o = 16; o; o >>= 1) {
        float w = __shfl_down_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, w) : v + w;
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0)
        red[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        v = (lane < nw) ? red[lane] : (is_max ? -INFINITY : 0.0f);
        for (int o = 16; o; o >>= 1) {
            float w = __shfl_down_sync(0xffffffffu, v, o);
            v = is_max ? fmaxf(v, w) : v + w;
        }
        if (lane == 0)
            red[0] = v;
    }
    __syncthreads();
    return red[0];
}

__global__ void softmax(const float *x, float *y, int rows, int cols)
{
    if (gridDim.x != rows) {
        int row = blockIdx.x * blockDim.x + threadIdx.x;
        if (row >= rows)
            return;
        const float *xr = x + (size_t)row * cols;
        float *yr = y + (size_t)row * cols;
        float max = xr[0];
        for (int j = 1; j < cols; j++)
            if (xr[j] > max)
                max = xr[j];
        float sum = 0.0f;
        for (int j = 0; j < cols; j++) {
            yr[j] = expf(xr[j] - max);
            sum += yr[j];
        }
        float inv = 1.0f / sum;
        for (int j = 0; j < cols; j++)
            yr[j] *= inv;
        return;
    }
    int row = blockIdx.x;
    const float *xr = x + (size_t)row * cols;
    float *yr = y + (size_t)row * cols;
    int tid = threadIdx.x;
    __shared__ float red[32];
    float m = -INFINITY;
    for (int j = tid; j < cols; j += blockDim.x)
        m = fmaxf(m, xr[j]);
    m = sm_block_reduce(m, red, 1);
    float s = 0.0f;
    for (int j = tid; j < cols; j += blockDim.x) {
        float e = expf(xr[j] - m);
        yr[j] = e;
        s += e;
    }
    s = sm_block_reduce(s, red, 0);
    float inv = 1.0f / s;
    for (int j = tid; j < cols; j += blockDim.x)
        yr[j] *= inv;
}
#endif

#ifdef __cplusplus
}
#endif