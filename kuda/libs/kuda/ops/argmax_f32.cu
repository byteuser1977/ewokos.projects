/*
 * argmax_f32.cu - index of the first maximum of x[0..n): the greedy-sampling
 * reduction, run on device so a decode step reads back 4 bytes instead of the
 * whole logits vector.  Ties keep the lowest index and NaNs never win, both
 * matching the sequential host argmax.  One block of 1024 threads, strided
 * partial max then a shared-memory tree reduction.
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

__global__ void argmax_f32(const float *x, int n, int *out)
{
#if defined(KUDA_SIM) || defined(KUDACC_M4)
    /* Apple9 compute subset (KUDACC_M4) declines shared memory / warp shuffle:
     * thread 0 of block 0 scans the whole vector serially.  Ties keep the
     * lowest index and NaNs never win, matching the sequential host argmax. */
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    *out = best;
#else
    __shared__ float sv[1024];
    __shared__ int si[1024];
    int tid = threadIdx.x;
    float bv = -3.402823466e38f;
    int bi = 0x7fffffff;
    /* float4 loads: one 16-byte transaction per thread per iteration */
    typedef struct { float x, y, z, w; } f4;
    const f4 *x4 = (const f4 *)x;
    int n4 = n >> 2;
    for (int i = tid; i < n4; i += blockDim.x) {
        f4 v = x4[i];
        int base = i * 4;
        if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
        if (v.y > bv || (v.y == bv && base + 1 < bi)) { bv = v.y; bi = base + 1; }
        if (v.z > bv || (v.z == bv && base + 2 < bi)) { bv = v.z; bi = base + 2; }
        if (v.w > bv || (v.w == bv && base + 3 < bi)) { bv = v.w; bi = base + 3; }
    }
    for (int i = (n4 << 2) + tid; i < n; i += blockDim.x) {
        float v = x[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s; s >>= 1) {
        if (tid < s) {
            float ov = sv[tid + s];
            int oi = si[tid + s];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0)
        *out = si[0] == 0x7fffffff ? 0 : si[0];
#endif
}


__global__ void argmax_f32_v2(const float *x, int n, int *out)
{
#ifdef KUDA_SIM
    if (blockIdx.x != 0 || threadIdx.x != 0)
        return;
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    *out = best;
#else
    __shared__ float sv[32];
    __shared__ int si[32];
    typedef struct { float x, y, z, w; } f4;
    const f4 *x4 = (const f4 *)x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarp = blockDim.x >> 5;
    int stride = blockDim.x;
    float bv = -3.402823466e38f;
    int bi = 0x7fffffff;
    int n4 = n >> 2;
#define AM_UPD(V, IDX) do { \
        float _v = (V); int _i = (IDX); \
        if (_v > bv || (_v == bv && _i < bi)) { bv = _v; bi = _i; } \
    } while (0)
    int i = tid;
    for (; i + 3 * stride < n4; i += 4 * stride) {
        f4 v0 = x4[i];
        f4 v1 = x4[i + stride];
        f4 v2 = x4[i + 2 * stride];
        f4 v3 = x4[i + 3 * stride];
        int b0 = i * 4, b1 = b0 + stride * 4;
        int b2 = b0 + stride * 8, b3 = b0 + stride * 12;
        AM_UPD(v0.x, b0); AM_UPD(v0.y, b0 + 1); AM_UPD(v0.z, b0 + 2); AM_UPD(v0.w, b0 + 3);
        AM_UPD(v1.x, b1); AM_UPD(v1.y, b1 + 1); AM_UPD(v1.z, b1 + 2); AM_UPD(v1.w, b1 + 3);
        AM_UPD(v2.x, b2); AM_UPD(v2.y, b2 + 1); AM_UPD(v2.z, b2 + 2); AM_UPD(v2.w, b2 + 3);
        AM_UPD(v3.x, b3); AM_UPD(v3.y, b3 + 1); AM_UPD(v3.z, b3 + 2); AM_UPD(v3.w, b3 + 3);
    }
    for (; i < n4; i += stride) {
        f4 v = x4[i];
        int base = i * 4;
        AM_UPD(v.x, base); AM_UPD(v.y, base + 1); AM_UPD(v.z, base + 2); AM_UPD(v.w, base + 3);
    }
#undef AM_UPD
    for (int j = (n4 << 2) + tid; j < n; j += stride) {
        float v = x[j];
        if (v > bv || (v == bv && j < bi)) { bv = v; bi = j; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float rv = (lane < nwarp) ? sv[lane] : -3.402823466e38f;
        int ri = (lane < nwarp) ? si[lane] : 0x7fffffff;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, rv, off);
            int oi = __shfl_down_sync(0xffffffffu, ri, off);
            if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
        }
        if (lane == 0)
            *out = ri == 0x7fffffff ? 0 : ri;
    }
#endif
}




#ifdef KUDACC_V3D
/* V3D subset image: no shared memory and at most 256 threads per workgroup,
 * so the tree reduction above is omitted.  1024 threads (4 workgroups of
 * 256) stride over x[0..n) and each writes its (value bits, index) pair;
 * the caller reduces the 1024 pairs with the same NaN/tie rules. */
__global__ void __launch_bounds__(256)
argmax_f32_parts(const float *x, int n, int *out)
{
#ifndef KUDA_SIM
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 1024)
        return;
    float bv = -3.402823466e38f;
    int bi = 0x7fffffff;
    for (int i = tid; i < n; i += 1024) {
        float v = x[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    union { float f; unsigned int u; } cvt;
    cvt.f = bv;
    out[2 * tid] = (int)cvt.u;
    out[2 * tid + 1] = bi;
#endif
}
#endif

#ifdef __cplusplus
}
#endif
