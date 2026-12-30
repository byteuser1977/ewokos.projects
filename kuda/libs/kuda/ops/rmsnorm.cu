/*
 * rmsnorm.cu - y = gamma * x / sqrt(mean(x^2) + eps), per row.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 * GPU: gridDim.x == rows selects block-per-row (float4 + warp/block
 * reduction); any other 1D config runs the legacy one-thread-per-row path,
 * so older launch configs keep working.
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#include <stdio.h>
#include <stdlib.h>
#endif
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef KUDA_SIM
__global__ void rmsnorm(const float *x, const float *gamma, float *y,
                        int rows, int cols, float eps)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const float *xr = x + row * cols;
    float *yr = y + row * cols;

    float ss = 0.0f;
    for (int j = 0; j < cols; j++)
        ss += xr[j] * xr[j];
    float inv = 1.0f / sqrtf(ss / (float)cols + eps);
    if (row == 0 && getenv("LLM_DBG"))
        printf("DBG rmsnorm ss=%.6g cols=%d eps=%.6g inv=%.6g xr0=%.6g\n",
               ss, cols, eps, inv, xr[0]);
    for (int j = 0; j < cols; j++)
        yr[j] = gamma[j] * xr[j] * inv;
}
#else
#ifdef KUDACC_QC
/* Workgroup-cooperative rmsnorm (rmsnorm.comp): one 64-thread workgroup per
 * row, 8-wide strided loads, two-level shared reduction.  The FP op order
 * (pairwise sum tree, inversesqrt, gamma*v*inv) matches the .comp exactly,
 * so greedy ids stay bit-identical to the generate.c image. */
__global__ void __launch_bounds__(64) rmsnorm(const float *x, const float *gamma, float *y,
                        int rows, int cols, float eps)
{
    __shared__ float red[64];
    __shared__ float red2[8];
    uint32_t row = blockIdx.x;
    if (row >= (uint32_t)rows)
        return;
    uint32_t lane = threadIdx.x;
    uint32_t n = (uint32_t)cols;
    uint32_t rb = row * n;
    float ss = 0.0f;
    for (uint32_t j = lane * 8u; j < n; j += 512u) {
        if (j + 8u <= n) {
            uint32_t o = rb + j;
            float v0 = x[o], v1 = x[o + 1u], v2 = x[o + 2u], v3 = x[o + 3u];
            float v4 = x[o + 4u], v5 = x[o + 5u], v6 = x[o + 6u], v7 = x[o + 7u];
            ss += ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) +
                  ((v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7));
        } else {
            for (uint32_t i = j; i < n; i++) {
                float v = x[rb + i];
                ss += v * v;
            }
        }
    }
    red[lane] = ss;
    __syncthreads();
    if (lane < 8u) {
        uint32_t b = lane * 8u;
        red2[lane] = ((red[b] + red[b + 1u]) + (red[b + 2u] + red[b + 3u])) +
                     ((red[b + 4u] + red[b + 5u]) + (red[b + 6u] + red[b + 7u]));
    }
    __syncthreads();
    float tot = ((red2[0] + red2[1]) + (red2[2] + red2[3])) +
                ((red2[4] + red2[5]) + (red2[6] + red2[7]));
    float inv = rsqrtf(tot / (float)cols + eps);
    for (uint32_t j = lane * 8u; j < n; j += 512u) {
        if (j + 8u <= n) {
            uint32_t o = rb + j;
            float v0 = x[o], v1 = x[o + 1u], v2 = x[o + 2u], v3 = x[o + 3u];
            float v4 = x[o + 4u], v5 = x[o + 5u], v6 = x[o + 6u], v7 = x[o + 7u];
            y[o] = gamma[j] * v0 * inv;
            y[o + 1u] = gamma[j + 1u] * v1 * inv;
            y[o + 2u] = gamma[j + 2u] * v2 * inv;
            y[o + 3u] = gamma[j + 3u] * v3 * inv;
            y[o + 4u] = gamma[j + 4u] * v4 * inv;
            y[o + 5u] = gamma[j + 5u] * v5 * inv;
            y[o + 6u] = gamma[j + 6u] * v6 * inv;
            y[o + 7u] = gamma[j + 7u] * v7 * inv;
        } else {
            for (uint32_t i = j; i < n; i++)
                y[rb + i] = gamma[i] * x[rb + i] * inv;
        }
    }
}
#elif defined(KUDACC_PORTABLE) && !defined(KUDACC_RV) && !defined(KUDACC_AMDGPU) && !defined(KUDACC_VK)
/* V3D / portable: no shared memory or warp shuffle on the CSD CL route, so
 * one thread per row walks the whole row twice (sum-of-squares, then
 * normalize).  Grid-stride over rows: any 1D launch covers every row, and
 * the launcher may collapse the dispatch grid. */
// v3d_grid_stride
__global__ void rmsnorm(const float *x, const float *gamma, float *y,
                        int rows, int cols, float eps)
{
    int stride = gridDim.x * blockDim.x;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += stride) {
        const float *xr = x + (size_t)row * cols;
        float *yr = y + (size_t)row * cols;
        float ss = 0.0f;
        for (int j = 0; j < cols; j++)
            ss += xr[j] * xr[j];
        float inv = 1.0f / sqrtf(ss / (float)cols + eps);
        for (int j = 0; j < cols; j++)
            yr[j] = gamma[j] * xr[j] * inv;
    }
}
#else
__device__ __forceinline__ float rms_block_sum(float v, float *red)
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

__global__ void rmsnorm(const float *x, const float *gamma, float *y,
                        int rows, int cols, float eps)
{
    if (gridDim.x != rows) {
        int row = blockIdx.x * blockDim.x + threadIdx.x;
        if (row >= rows)
            return;
        const float *xr = x + (size_t)row * cols;
        float *yr = y + (size_t)row * cols;
        float ss = 0.0f;
        for (int j = 0; j < cols; j++)
            ss += xr[j] * xr[j];
        float inv = 1.0f / sqrtf(ss / (float)cols + eps);
        for (int j = 0; j < cols; j++)
            yr[j] = gamma[j] * xr[j] * inv;
        return;
    }
    int row = blockIdx.x;
    const float *xr = x + (size_t)row * cols;
    float *yr = y + (size_t)row * cols;
    int tid = threadIdx.x;
    __shared__ float red[32];
    int vec = (cols & 3) == 0 &&
        (((uintptr_t)xr | (uintptr_t)yr | (uintptr_t)gamma) & 15) == 0;
    float ss = 0.0f;
    if (vec) {
        const float4 *x4 = (const float4 *)xr;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 v = x4[j];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x) {
            float v = xr[j];
            ss += v * v;
        }
    }
    float inv = rsqrtf(rms_block_sum(ss, red) / (float)cols + eps);
    if (vec) {
        const float4 *x4 = (const float4 *)xr;
        const float4 *g4 = (const float4 *)gamma;
        float4 *y4 = (float4 *)yr;
        for (int j = tid; j < cols >> 2; j += blockDim.x) {
            float4 v = x4[j], g = g4[j];
            y4[j] = make_float4(v.x * inv * g.x, v.y * inv * g.y,
                                v.z * inv * g.z, v.w * inv * g.w);
        }
    } else {
        for (int j = tid; j < cols; j += blockDim.x)
            yr[j] = gamma[j] * xr[j] * inv;
    }
}
#endif /* KUDACC_QC / KUDACC_PORTABLE */

#ifndef KUDA_SIM
/* Split rmsnorm for no-smem/no-shuffle subsets (Apple9, V3D CSD): the
 * portable one-thread-per-row body serializes every load on decode-sized
 * rows (~1 ms for 1024 floats).  Pass 1 sums squares in 32-column chunks
 * (one thread per (row,chunk)), pass 2 reduces the chunk partials serially
 * per row into inv, pass 3 applies gamma*x*inv with one thread per element.
 * The chunked sum-of-squares changes the FP association (ids-verified, not
 * bit-identical); inv keeps 1/sqrtf and the apply keeps the reference
 * gamma*x*inv order.  Extra launches ride free inside a batched Work. */
// v3d_grid_stride
__global__ void rmsnorm_ss(const float *x, float *part, int rows, int cols,
                           int C)
{
    int n = rows * C;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        int row = i / C, c = i - row * C;
        int j0 = c * 32, j1 = j0 + 32 < cols ? j0 + 32 : cols;
        const float *xr = x + (size_t)row * cols;
        float ss = 0.0f;
        for (int j = j0; j < j1; j++)
            ss += xr[j] * xr[j];
        part[i] = ss;
    }
}

// v3d_grid_stride
__global__ void rmsnorm_inv(const float *part, float *inv, int rows, int cols,
                            int C, float eps)
{
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += gridDim.x * blockDim.x) {
        const float *p = part + (size_t)row * C;
        float ss = 0.0f;
        for (int c = 0; c < C; c++)
            ss += p[c];
        inv[row] = 1.0f / sqrtf(ss / (float)cols + eps);
    }
}

// v3d_grid_stride
__global__ void rmsnorm_apply(const float *x, const float *gamma,
                              const float *inv, float *y, int rows, int cols)
{
    int n = rows * cols;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        int row = i / cols, j = i - row * cols;
        y[i] = gamma[j] * x[i] * inv[row];
    }
}
#endif /* !KUDA_SIM */
#endif /* KUDA_SIM */

#ifdef __cplusplus
}
#endif