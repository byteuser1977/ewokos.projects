/*
 * gemv.cu - y = W * x + bias, W row-major [N, K].  bias may be NULL.
 * Single source: nvcc -arch=sm_87 -cubin (GPU, warp-per-row with float4
 * coalesced reads + shuffle reduction) or cc -x c -DKUDA_SIM (CPU sim,
 * one-thread-per-row scalar twin).  The GPU path is grid-stride over rows,
 * so any 1D launch config works.
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef KUDA_SIM
__global__ void gemv(const float *W, const float *x, const float *bias,
                     float *y, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    const float *w = W + (size_t)i * K;
    float acc = bias ? bias[i] : 0.0f;
    for (int k = 0; k < K; k++)
        acc += w[k] * x[k];
    y[i] = acc;
}
#else
#if defined(KUDACC_PORTABLE) && !defined(KUDACC_RV) && !defined(KUDACC_QC) && !defined(KUDACC_VK)
/* V3D / portable: no warp shuffle on the CSD CL route, so one thread per
 * row dots the whole row serially.  Grid-stride over rows: any 1D launch
 * covers every row and the launcher may collapse the dispatch grid.
 * QC (Adreno) is excluded: it has warp shuffle + float4, so it takes the
 * warp-per-row coalesced body below (the scalar form here strands 31/32
 * lanes under the launcher's warp-per-row grid). */
// v3d_grid_stride
__global__ void gemv(const float *W, const float *x, const float *bias,
                     float *y, int N, int K)
{
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) {
        const float *w = W + (size_t)i * K;
        float acc = bias ? bias[i] : 0.0f;
        for (int k = 0; k < K; k++)
            acc += w[k] * x[k];
        y[i] = acc;
    }
}
#else
// v3d_grid_stride
__global__ void gemv(const float *W, const float *x, const float *bias,
                     float *y, int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int vec = (K & 3) == 0 && (((uintptr_t)W | (uintptr_t)x) & 15) == 0;
    for (int i = warp; i < N; i += nw) {
        const float *w = W + (size_t)i * K;
        float acc = 0.0f;
        if (vec) {
            const float4 *w4 = (const float4 *)w;
            const float4 *x4 = (const float4 *)x;
            for (int j = lane; j < K >> 2; j += 32) {
                float4 a = w4[j], b = x4[j];
                acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        } else {
            for (int k = lane; k < K; k += 32)
                acc += w[k] * x[k];
        }
        for (int o = 16; o; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0)
            y[i] = acc + (bias ? bias[i] : 0.0f);
    }
}
#endif /* KUDACC_PORTABLE */
#endif /* KUDA_SIM */

#ifdef __cplusplus
}
#endif