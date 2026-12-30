/*
 * nvfp4_gemv.cu - y = W * x with W in GGML NVFP4 blocks (36 B = 64 weights):
 * 4 UE4M3 sub-block scales followed by 32 packed E2M1 nibble bytes.
 * K must be a multiple of 256 (4 blocks); dense kllm matrices satisfy this.
 */
#include <stdint.h>
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifdef KUDA_SIM
void nvfp4_gemv(const uint8_t *W, const float *x, float *y,
                int N, int K, float wscale)
{
    static const int kVal[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                                 0, -1, -2, -3, -4, -6, -8, -12};
    if (K <= 0 || (K & 63) != 0) return;
    const int nb = K >> 6;
    for (int r = 0; r < N; ++r) {
        const uint8_t *row = W + (size_t)r * (size_t)nb * 36;
        float sum = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t *blk = row + (size_t)b * 36;
            for (int s = 0; s < 4; ++s) {
                int u = blk[s];
                float sc = 0.0f;
                if (u != 0 && u != 0x7f) {
                    int exp = (u >> 3) & 0x0f;
                    int man = u & 0x07;
                    if (exp == 0) sc = (float)man * (1.0f / 1024.0f);
                    else {
                        uint32_t bits = ((uint32_t)(exp + 119) << 23) |
                                        ((uint32_t)man << 20);
                        __builtin_memcpy(&sc, &bits, sizeof(sc));
                    }
                }
                for (int j = 0; j < 8; ++j) {
                    const uint8_t q = blk[4 + s * 8 + j];
                    const float *xb = x + (size_t)b * 64 + s * 16;
                    sum += sc * ((float)kVal[q & 0x0f] * xb[j] +
                                 (float)kVal[q >> 4] * xb[j + 8]);
                }
            }
        }
        y[r] = sum * wscale;
    }
}
void nvfp4_gemv3(const uint8_t *W0, const uint8_t *W1, const uint8_t *W2,
                 float *Y0, float *Y1, float *Y2, int N0, int N1, int N2,
                 const float *x, int K)
{
    (void)W0; (void)W1; (void)W2; (void)Y0; (void)Y1; (void)Y2;
    (void)N0; (void)N1; (void)N2; (void)x; (void)K;
}

#else
static __device__ __forceinline__ float nvfp4_ue4m3_calc(int u)
{
    if (u == 0 || u == 0x7f)
        return 0.0f;
    int exp = (u >> 3) & 0x0f;
    int man = u & 0x07;
    if (exp == 0)
        return (float)man * (1.0f / 1024.0f);
    return __uint_as_float((uint32_t)(exp + 119) << 23 |
                           (uint32_t)(man << 20));
}

static __device__ __forceinline__ float nvfp4_nib_calc(int n)
{
    int sign = n & 8;
    int mag = n & 7;
    int e = mag >> 1;
    int m = mag & 1;
    float v = (float)(e ? ((2 + m) << (e - 1)) : m);
    return sign ? -v : v;
}

__global__ void nvfp4_gemv(const uint8_t *W, const float *x, float *y,
                           int N, int K, float wscale)
{
    if (K <= 0 || (K & 255) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    if (threadIdx.x < 16)
        lut[threadIdx.x] = nvfp4_nib_calc((int)threadIdx.x);
    if (threadIdx.x < 128)
        stab[threadIdx.x] = nvfp4_ue4m3_calc((int)threadIdx.x);
    __syncthreads();

    const int nb = K >> 6;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nw = (gridDim.x * blockDim.x) >> 5;
    const int group = lane >> 3;
    const int word = lane & 7;
    const int sub = word >> 1;
    const int jbase = (word & 1) << 2;
    for (int r = warp; r < N; r += nw) {
        const uint8_t *row = W + (size_t)r * (size_t)nb * 36;
        float sum = 0.0f;
        for (int b = 0; b < nb; b += 4) {
            const uint8_t *blk = row + (size_t)(b + group) * 36;
            uint32_t qw = *(const uint32_t *)(blk + 4 + word * 4);
            float sc = stab[(int)blk[sub]];
            const float4 *xb = (const float4 *)(x + (size_t)(b + group) * 64 +
                                                sub * 16 + jbase);
            float4 xl = xb[0];
            float4 xh = xb[2];
            uint32_t q0 = qw & 0xffu;
            uint32_t q1 = (qw >> 8) & 0xffu;
            uint32_t q2 = (qw >> 16) & 0xffu;
            uint32_t q3 = (qw >> 24) & 0xffu;
            float d0 = sc * (lut[q0 & 0x0f] * xl.x + lut[q0 >> 4] * xh.x);
            float d1 = sc * (lut[q1 & 0x0f] * xl.y + lut[q1 >> 4] * xh.y);
            float d2 = sc * (lut[q2 & 0x0f] * xl.z + lut[q2 >> 4] * xh.z);
            float d3 = sc * (lut[q3 & 0x0f] * xl.w + lut[q3 >> 4] * xh.w);
            sum += (d0 + d1) + (d2 + d3);
        }
        for (int off = 16; off; off >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0)
            y[r] = sum * wscale;
    }
}
__global__ void nvfp4_gemv3(const uint8_t *W0, const uint8_t *W1, const uint8_t *W2,
                            float *Y0, float *Y1, float *Y2, int N0, int N1, int N2,
                            const float *x, int K)
{
    if (K <= 0 || (K & 255) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    if (threadIdx.x < 16)
        lut[threadIdx.x] = nvfp4_nib_calc((int)threadIdx.x);
    if (threadIdx.x < 128)
        stab[threadIdx.x] = nvfp4_ue4m3_calc((int)threadIdx.x);
    __syncthreads();
    const int nb = K >> 6;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nw = (gridDim.x * blockDim.x) >> 5;
    const int group = lane >> 3;
    const int word = lane & 7;
    const int sub = word >> 1;
    const int jbase = (word & 1) << 2;
    int maxN = N0;
    if (N1 > maxN) maxN = N1;
    if (N2 > maxN) maxN = N2;
    for (int r = warp; r < maxN; r += nw) {
        const int has1 = (r < N1);
        const int has2 = (r < N2);
        const uint8_t *R0 = W0 + (size_t)r * (size_t)nb * 36;
        const uint8_t *R1 = has1 ? W1 + (size_t)r * (size_t)nb * 36 : R0;
        const uint8_t *R2 = has2 ? W2 + (size_t)r * (size_t)nb * 36 : R0;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (int b = 0; b < nb; b += 4) {
            const float4 *xb = (const float4 *)(x + (size_t)(b + group) * 64 +
                                                sub * 16 + jbase);
            float4 xl = xb[0];
            float4 xh = xb[2];
            const uint8_t *blk = R0 + (size_t)(b + group) * 36;
            uint32_t qw = *(const uint32_t *)(blk + 4 + word * 4);
            float sc = stab[(int)blk[sub]];
            uint32_t q0 = qw & 255u, q1 = (qw >> 8) & 255u;
            uint32_t q2 = (qw >> 16) & 255u, q3 = qw >> 24;
            s0 += sc * ((lut[q0 & 15u] * xl.x + lut[q0 >> 4] * xh.x) +
                        (lut[q1 & 15u] * xl.y + lut[q1 >> 4] * xh.y) +
                        (lut[q2 & 15u] * xl.z + lut[q2 >> 4] * xh.z) +
                        (lut[q3 & 15u] * xl.w + lut[q3 >> 4] * xh.w));
            if (has1) {
                blk = R1 + (size_t)(b + group) * 36;
                qw = *(const uint32_t *)(blk + 4 + word * 4);
                sc = stab[(int)blk[sub]];
                q0 = qw & 255u; q1 = (qw >> 8) & 255u;
                q2 = (qw >> 16) & 255u; q3 = qw >> 24;
                s1 += sc * ((lut[q0 & 15u] * xl.x + lut[q0 >> 4] * xh.x) +
                            (lut[q1 & 15u] * xl.y + lut[q1 >> 4] * xh.y) +
                            (lut[q2 & 15u] * xl.z + lut[q2 >> 4] * xh.z) +
                            (lut[q3 & 15u] * xl.w + lut[q3 >> 4] * xh.w));
            }
            if (has2) {
                blk = R2 + (size_t)(b + group) * 36;
                qw = *(const uint32_t *)(blk + 4 + word * 4);
                sc = stab[(int)blk[sub]];
                q0 = qw & 255u; q1 = (qw >> 8) & 255u;
                q2 = (qw >> 16) & 255u; q3 = qw >> 24;
                s2 += sc * ((lut[q0 & 15u] * xl.x + lut[q0 >> 4] * xh.x) +
                            (lut[q1 & 15u] * xl.y + lut[q1 >> 4] * xh.y) +
                            (lut[q2 & 15u] * xl.z + lut[q2 >> 4] * xh.z) +
                            (lut[q3 & 15u] * xl.w + lut[q3 >> 4] * xh.w));
            }
        }
        for (int off = 16; off; off >>= 1) {
            s0 += __shfl_down_sync(0xffffffffu, s0, off);
            s1 += __shfl_down_sync(0xffffffffu, s1, off);
            s2 += __shfl_down_sync(0xffffffffu, s2, off);
        }
        if (lane == 0) {
            if (r < N0) Y0[r] = s0;
            if (has1) Y1[r] = s1;
            if (has2) Y2[r] = s2;
        }
    }
}

/* ---- streaming read probe (same signature as ops/bw_read.cu) ---- */
__global__ void bw_read(const float4 *p, long n4, int *out)
{
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (long i = tid; i < n4; i += stride) {
        float4 v = p[i];
        s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
    }
    float s = (s0 + s1) + (s2 + s3);
    if (s == 12345.678f && s0 == -1.0f)
        out[0] = (int)s;
}

/* ---- shared-x NVFP4 GEMV for K <= 2048 ----
 * x is laid out conflict-free per 64-element block: 8 lanes of a group each
 * get 8 consecutive floats at stride 12 floats (bank-disjoint 4-bank sets). */
#define NVFP4_SHX_STRIDE 96

static __device__ __forceinline__ void nvfp4_load_xs(float *xs, const float *x, int K)
{
    const int pairs = (K >> 6) << 3;
    for (int t = (int)threadIdx.x; t < pairs; t += (int)blockDim.x) {
        int c = t >> 3;
        int w = t & 7;
        int sub = w >> 1;
        int jb = (w & 1) << 2;
        const float *xp = x + (size_t)c * 64 + sub * 16 + jb;
        float *sp = xs + c * NVFP4_SHX_STRIDE + w * 12;
        *(float4 *)sp = *(const float4 *)xp;
        *(float4 *)(sp + 4) = *(const float4 *)(xp + 8);
    }
}

__global__ void nvfp4_embed_row(const uint8_t *W, float *out, int row, int K)
{
    if (K <= 0 || (K & 255) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    if (threadIdx.x < 16)
        lut[threadIdx.x] = nvfp4_nib_calc((int)threadIdx.x);
    if (threadIdx.x < 128)
        stab[threadIdx.x] = nvfp4_ue4m3_calc((int)threadIdx.x);
    __syncthreads();
    const int nb = K >> 6;
    const uint8_t *rp = W + (size_t)row * (size_t)nb * 36;
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < K; i += stride) {
        int b = i >> 6;
        int pos = i & 63;
        int s = pos >> 4;
        int j = pos & 15;
        const uint8_t *blk = rp + b * 36;
        int byte = (int)blk[4 + s * 8 + (j & 7)];
        int nib = (j & 8) ? (byte >> 4) : (byte & 15);
        out[i] = lut[nib] * stab[(int)blk[s]];
    }
}

__global__ void nvfp4_embed_row_dev(const uint8_t *W, float *out,
                                    const int *row_dev, int K)
{
    if (K <= 0 || (K & 255) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    if (threadIdx.x < 16)
        lut[threadIdx.x] = nvfp4_nib_calc((int)threadIdx.x);
    if (threadIdx.x < 128)
        stab[threadIdx.x] = nvfp4_ue4m3_calc((int)threadIdx.x);
    __syncthreads();
    const int row = *row_dev;
    const int nb = K >> 6;
    const uint8_t *rp = W + (size_t)row * (size_t)nb * 36;
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < K; i += stride) {
        int b = i >> 6;
        int pos = i & 63;
        int s = pos >> 4;
        int j = pos & 15;
        const uint8_t *blk = rp + b * 36;
        int byte = (int)blk[4 + s * 8 + (j & 7)];
        int nib = (j & 8) ? (byte >> 4) : (byte & 15);
        out[i] = lut[nib] * stab[(int)blk[s]];
    }
}

/* ---- repacked layout: per row [nb*4 scale bytes][nb*32 qs bytes] ---- */







#define NV4DOT(sc, qw, xl, xh) \
    ((sc) * ( (lut[(qw) & 15u] * (xl).x + lut[((qw) >> 4) & 15u] * (xh).x) + \
              (lut[((qw) >> 8) & 15u] * (xl).y + lut[((qw) >> 12) & 15u] * (xh).y) + \
              (lut[((qw) >> 16) & 15u] * (xl).z + lut[((qw) >> 20) & 15u] * (xh).z) + \
              (lut[((qw) >> 24) & 15u] * (xl).w + lut[((qw) >> 28) & 15u] * (xh).w) ))

/* 4 rows per block, 4 warps each taking 1/4 of K: x is reused across 4 rows. */
__global__ void nvfp4_gemv_r4s4(const uint8_t *W, const float *x, float *y,
                                int N, int K, float wscale)
{
    if (K <= 0 || (K & 255) != 0 || (N & 3) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    __shared__ float red[16];
    const int tid = (int)threadIdx.x;
    if (tid < 16)
        lut[tid] = nvfp4_nib_calc(tid);
    if (tid < 128)
        stab[tid] = nvfp4_ue4m3_calc(tid);
    __syncthreads();
    const int nb = K >> 6;
    const int rb = nb * 36;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int group = lane >> 3;
    const int word = lane & 7;
    const int sub = word >> 1;
    const int jbase = (word & 1) << 2;
    const int rbase = (int)blockIdx.x * 4;
    const uint8_t *R0 = W + (size_t)rbase * (size_t)rb;
    const uint8_t *R1 = R0 + rb;
    const uint8_t *R2 = R1 + rb;
    const uint8_t *R3 = R2 + rb;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int iters = nb >> 2;
    for (int t = w; t < iters; t += 4) {
        const int b = t << 2;
        const float4 *xb = (const float4 *)(x + (size_t)(b + group) * 64 +
                                            sub * 16 + jbase);
        float4 xl = xb[0];
        float4 xh = xb[2];
        const size_t off = (size_t)(b + group) * 36 + 4 + word * 4;
        const size_t soff = (size_t)(b + group) * 36 + sub;
        uint32_t qw0 = *(const uint32_t *)(R0 + off);
        uint32_t qw1 = *(const uint32_t *)(R1 + off);
        uint32_t qw2 = *(const uint32_t *)(R2 + off);
        uint32_t qw3 = *(const uint32_t *)(R3 + off);
        float sc0 = stab[(int)R0[soff]];
        float sc1 = stab[(int)R1[soff]];
        float sc2 = stab[(int)R2[soff]];
        float sc3 = stab[(int)R3[soff]];
        s0 += NV4DOT(sc0, qw0, xl, xh);
        s1 += NV4DOT(sc1, qw1, xl, xh);
        s2 += NV4DOT(sc2, qw2, xl, xh);
        s3 += NV4DOT(sc3, qw3, xl, xh);
    }
    for (int off = 16; off; off >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, off);
        s1 += __shfl_down_sync(0xffffffffu, s1, off);
        s2 += __shfl_down_sync(0xffffffffu, s2, off);
        s3 += __shfl_down_sync(0xffffffffu, s3, off);
    }
    if (lane == 0) {
        red[w * 4 + 0] = s0;
        red[w * 4 + 1] = s1;
        red[w * 4 + 2] = s2;
        red[w * 4 + 3] = s3;
    }
    __syncthreads();
    {
        int li = lane & 3;
        float v = red[li] + red[4 + li] + red[8 + li] + red[12 + li];
        if (w == 0 && lane < 4)
            y[rbase + lane] = v * wscale;
    }
}

/* 4 rows per block, 2 row-pairs x 2 warps splitting K: x reused across 2 rows. */

static __device__ __forceinline__ float nv4_silu(float x)
{
    if (x > 60.0f)
        return x;
    if (x < -60.0f)
        return 0.0f;
    float z = -x * 1.4426950408889634f;      /* -x * log2(e) */
    int n = (int)z;
    float f = z - (float)n;
    if (f < 0.0f) { f += 1.0f; n -= 1; }
    float t = (f - 0.5f) * 0.6931471805599453f;
    float p = 1.0f / 5040.0f;
    p = p * t + 1.0f / 720.0f;
    p = p * t + 1.0f / 120.0f;
    p = p * t + 1.0f / 24.0f;
    p = p * t + 1.0f / 6.0f;
    p = p * t + 0.5f;
    p = p * t + 1.0f;
    p = p * t + 1.0f;
    p = p * 1.4142135623730951f;             /* 2^0.5 * exp(t) = 2^f */
    float e = p * __uint_as_float((uint32_t)(n + 127) << 23);
    float d = 1.0f + e;
    float r = __uint_as_float(0x7EF311C3u - __float_as_uint(d));
    r = r * (2.0f - d * r);
    r = r * (2.0f - d * r);
    r = r * (2.0f - d * r);
    return x * r;
}

/* Single-layout gate/up + SiLU: h[r] = silu(Wg*x) * (Wu*x). */
__global__ void nvfp4_gate_silu(const uint8_t *Wg, const uint8_t *Wu,
                                float *h, int N, const float *x, int K)
{
    if (K <= 0 || (K & 255) != 0 || (N & 3) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    __shared__ float red[32];
    const int tid = (int)threadIdx.x;
    if (tid < 16)
        lut[tid] = nvfp4_nib_calc(tid);
    if (tid < 128)
        stab[tid] = nvfp4_ue4m3_calc(tid);
    __syncthreads();
    const int nb = K >> 6;
    const int rb = nb * 36;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int group = lane >> 3;
    const int word = lane & 7;
    const int sub = word >> 1;
    const int jbase = (word & 1) << 2;
    const int rbase = (int)blockIdx.x * 4;
    const uint8_t *G0 = Wg + (size_t)rbase * (size_t)rb;
    const uint8_t *U0 = Wu + (size_t)rbase * (size_t)rb;
    const uint8_t *G1 = G0 + rb, *G2 = G0 + rb * 2, *G3 = G0 + rb * 3;
    const uint8_t *U1 = U0 + rb, *U2 = U0 + rb * 2, *U3 = U0 + rb * 3;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    const int iters = nb >> 2;
    for (int t = w; t < iters; t += 4) {
        const int b = t << 2;
        const float4 *xb = (const float4 *)(x + (size_t)(b + group) * 64 +
                                            sub * 16 + jbase);
        float4 xl = xb[0];
        float4 xh = xb[2];
        const size_t off = (size_t)(b + group) * 36 + 4 + word * 4;
        const size_t soff = (size_t)(b + group) * 36 + sub;
        {
            uint32_t q0 = *(const uint32_t *)(G0 + off);
            uint32_t q1 = *(const uint32_t *)(G1 + off);
            uint32_t q2 = *(const uint32_t *)(G2 + off);
            uint32_t q3 = *(const uint32_t *)(G3 + off);
            float c0 = stab[(int)(G0[soff] & 127)];
            float c1 = stab[(int)(G1[soff] & 127)];
            float c2 = stab[(int)(G2[soff] & 127)];
            float c3 = stab[(int)(G3[soff] & 127)];
            g0 += NV4DOT(c0, q0, xl, xh);
            g1 += NV4DOT(c1, q1, xl, xh);
            g2 += NV4DOT(c2, q2, xl, xh);
            g3 += NV4DOT(c3, q3, xl, xh);
        }
        {
            uint32_t q0 = *(const uint32_t *)(U0 + off);
            uint32_t q1 = *(const uint32_t *)(U1 + off);
            uint32_t q2 = *(const uint32_t *)(U2 + off);
            uint32_t q3 = *(const uint32_t *)(U3 + off);
            float c0 = stab[(int)(U0[soff] & 127)];
            float c1 = stab[(int)(U1[soff] & 127)];
            float c2 = stab[(int)(U2[soff] & 127)];
            float c3 = stab[(int)(U3[soff] & 127)];
            u0 += NV4DOT(c0, q0, xl, xh);
            u1 += NV4DOT(c1, q1, xl, xh);
            u2 += NV4DOT(c2, q2, xl, xh);
            u3 += NV4DOT(c3, q3, xl, xh);
        }
    }
    for (int off = 16; off; off >>= 1) {
        g0 += __shfl_down_sync(0xffffffffu, g0, off);
        g1 += __shfl_down_sync(0xffffffffu, g1, off);
        g2 += __shfl_down_sync(0xffffffffu, g2, off);
        g3 += __shfl_down_sync(0xffffffffu, g3, off);
        u0 += __shfl_down_sync(0xffffffffu, u0, off);
        u1 += __shfl_down_sync(0xffffffffu, u1, off);
        u2 += __shfl_down_sync(0xffffffffu, u2, off);
        u3 += __shfl_down_sync(0xffffffffu, u3, off);
    }
    if (lane == 0) {
        red[w * 8 + 0] = g0;
        red[w * 8 + 1] = g1;
        red[w * 8 + 2] = g2;
        red[w * 8 + 3] = g3;
        red[w * 8 + 4] = u0;
        red[w * 8 + 5] = u1;
        red[w * 8 + 6] = u2;
        red[w * 8 + 7] = u3;
    }
    __syncthreads();
    {
        int li = lane & 3;
        float sg = (red[li] + red[8 + li]) + (red[16 + li] + red[24 + li]);
        float su = (red[4 + li] + red[12 + li]) + (red[20 + li] + red[28 + li]);
        if (w == 0 && lane < 4)
            h[rbase + lane] = nv4_silu(sg) * su;
    }
}

__global__ void nvfp4_gemv_flat4(const uint8_t *W0, float *Y0, int N0,
                                 const uint8_t *W1, float *Y1, int N1,
                                 const uint8_t *W2, float *Y2, int N2,
                                 const float *x, int K)
{
    if (K <= 0 || (K & 255) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    __shared__ float red[16];
    const int tid = (int)threadIdx.x;
    if (tid < 16)
        lut[tid] = nvfp4_nib_calc(tid);
    if (tid < 128)
        stab[tid] = nvfp4_ue4m3_calc(tid);
    __syncthreads();
    const int gbase = (int)blockIdx.x * 4;
    const uint8_t *W;
    float *Y;
    int rbase, lim;
    if (gbase < N0) {
        W = W0; Y = Y0; rbase = gbase; lim = N0;
    } else if (W1 && gbase < N0 + N1) {
        W = W1; Y = Y1; rbase = gbase - N0; lim = N1;
    } else if (W2 && gbase < N0 + N1 + N2) {
        W = W2; Y = Y2; rbase = gbase - N0 - N1; lim = N2;
    } else {
        return;
    }
    if (rbase + 4 > lim)
        return;
    const int nb = K >> 6;
    const int rb = nb * 36;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int group = lane >> 3;
    const int word = lane & 7;
    const int sub = word >> 1;
    const int jbase = (word & 1) << 2;
    const uint8_t *R0 = W + (size_t)rbase * (size_t)rb;
    const uint8_t *R1 = R0 + rb;
    const uint8_t *R2 = R1 + rb;
    const uint8_t *R3 = R2 + rb;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int iters = nb >> 2;
    for (int t = w; t < iters; t += 4) {
        const int b = t << 2;
        const float4 *xb = (const float4 *)(x + (size_t)(b + group) * 64 +
                                            sub * 16 + jbase);
        float4 xl = xb[0];
        float4 xh = xb[2];
        const size_t off = (size_t)(b + group) * 36 + 4 + word * 4;
        const size_t soff = (size_t)(b + group) * 36 + sub;
        uint32_t qw0 = *(const uint32_t *)(R0 + off);
        uint32_t qw1 = *(const uint32_t *)(R1 + off);
        uint32_t qw2 = *(const uint32_t *)(R2 + off);
        uint32_t qw3 = *(const uint32_t *)(R3 + off);
        float sc0 = stab[(int)(R0[soff] & 127)];
        float sc1 = stab[(int)(R1[soff] & 127)];
        float sc2 = stab[(int)(R2[soff] & 127)];
        float sc3 = stab[(int)(R3[soff] & 127)];
        s0 += NV4DOT(sc0, qw0, xl, xh);
        s1 += NV4DOT(sc1, qw1, xl, xh);
        s2 += NV4DOT(sc2, qw2, xl, xh);
        s3 += NV4DOT(sc3, qw3, xl, xh);
    }
    for (int off = 16; off; off >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, off);
        s1 += __shfl_down_sync(0xffffffffu, s1, off);
        s2 += __shfl_down_sync(0xffffffffu, s2, off);
        s3 += __shfl_down_sync(0xffffffffu, s3, off);
    }
    if (lane == 0) {
        red[w * 4 + 0] = s0;
        red[w * 4 + 1] = s1;
        red[w * 4 + 2] = s2;
        red[w * 4 + 3] = s3;
    }
    __syncthreads();
    {
        int li = lane & 3;
        float v = red[li] + red[4 + li] + red[8 + li] + red[12 + li];
        if (w == 0 && lane < 4)
            Y[rbase + lane] = v;
    }
}



__global__ void nvfp4_qkv_norm_rope(
    const uint8_t *W0, float *Y0, int N0,
    const uint8_t *W1, float *Y1, int N1,
    const uint8_t *W2, float *Y2, int N2,
    const float *x, const float *gamma, float eps,
    int pos, float base, int hd, int K, const float *ssbuf)
{
    if (K <= 0 || (K & 255) != 0 || hd <= 0 || (hd & 3) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    __shared__ float red[16];
    __shared__ float nred[4];
    const int tid = (int)threadIdx.x;
    if (tid < 16)
        lut[tid] = nvfp4_nib_calc(tid);
    if (tid < 128)
        stab[tid] = nvfp4_ue4m3_calc(tid);
    const int npart = K >> 2;
    float ss = 0.0f;
    for (int i = tid; i < npart; i += 128)
        ss += ssbuf[i];
    for (int off = 16; off; off >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    if ((tid & 31) == 0)
        nred[tid >> 5] = ss;
    __syncthreads();
    const float inv = 1.0f / sqrtf((nred[0] + nred[1] + nred[2] + nred[3]) /
                                   (float)K + eps);
    const int gbase = (int)blockIdx.x * 4;
    const uint8_t *W;
    float *Y;
    int rbase, lim, do_rope;
    if (gbase < N0) {
        W = W0; Y = Y0; rbase = gbase; lim = N0; do_rope = 1;
    } else if (W1 && gbase < N0 + N1) {
        W = W1; Y = Y1; rbase = gbase - N0; lim = N1; do_rope = 1;
    } else if (W2 && gbase < N0 + N1 + N2) {
        W = W2; Y = Y2; rbase = gbase - N0 - N1; lim = N2; do_rope = 0;
    } else {
        return;
    }
    if (rbase + 4 > lim)
        return;
    const int nb = K >> 6;
    const int rb = nb * 36;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int group = lane >> 3;
    const int word = lane & 7;
    const int sub = word >> 1;
    const int jbase = (word & 1) << 2;
    const uint8_t *R0 = W + (size_t)rbase * (size_t)rb;
    const uint8_t *R1 = R0 + rb;
    const uint8_t *R2 = R1 + rb;
    const uint8_t *R3 = R2 + rb;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int iters = nb >> 2;
    for (int t = w; t < iters; t += 4) {
        const int b = t << 2;
        const size_t xoff = (size_t)(b + group) * 64 + sub * 16 + jbase;
        const float4 *xb = (const float4 *)(x + xoff);
        const float4 *gb = (const float4 *)(gamma + xoff);
        float4 xl = xb[0];
        float4 xh = xb[2];
        float4 gl = gb[0];
        float4 gh = gb[2];
        xl.x *= inv * gl.x; xl.y *= inv * gl.y;
        xl.z *= inv * gl.z; xl.w *= inv * gl.w;
        xh.x *= inv * gh.x; xh.y *= inv * gh.y;
        xh.z *= inv * gh.z; xh.w *= inv * gh.w;
        const size_t off = (size_t)(b + group) * 36 + 4 + word * 4;
        const size_t soff = (size_t)(b + group) * 36 + sub;
        uint32_t qw0 = *(const uint32_t *)(R0 + off);
        uint32_t qw1 = *(const uint32_t *)(R1 + off);
        uint32_t qw2 = *(const uint32_t *)(R2 + off);
        uint32_t qw3 = *(const uint32_t *)(R3 + off);
        float sc0 = stab[(int)(R0[soff] & 127)];
        float sc1 = stab[(int)(R1[soff] & 127)];
        float sc2 = stab[(int)(R2[soff] & 127)];
        float sc3 = stab[(int)(R3[soff] & 127)];
        s0 += NV4DOT(sc0, qw0, xl, xh);
        s1 += NV4DOT(sc1, qw1, xl, xh);
        s2 += NV4DOT(sc2, qw2, xl, xh);
        s3 += NV4DOT(sc3, qw3, xl, xh);
    }
    for (int off = 16; off; off >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, off);
        s1 += __shfl_down_sync(0xffffffffu, s1, off);
        s2 += __shfl_down_sync(0xffffffffu, s2, off);
        s3 += __shfl_down_sync(0xffffffffu, s3, off);
    }
    if (lane == 0) {
        red[w * 4 + 0] = s0;
        red[w * 4 + 1] = s1;
        red[w * 4 + 2] = s2;
        red[w * 4 + 3] = s3;
    }
    __syncthreads();
    if (w == 0) {
        int li = lane & 3;
        float v = red[li] + red[4 + li] + red[8 + li] + red[12 + li];
        if (do_rope) {
            float pv = __shfl_xor_sync(0xffffffffu, v, 1);
            int j = (((rbase % hd) + li) >> 1);
            float freq = powf(base, -(float)(2 * j) / (float)hd);
            float ang = (float)pos * freq;
            float c = cosf(ang), sn = sinf(ang);
            float out = (li & 1) ? (pv * sn + v * c) : (v * c - pv * sn);
            if (lane < 4)
                Y[rbase + lane] = out;
        } else if (lane < 4) {
            Y[rbase + lane] = v;
        }
    }
}

__global__ void nvfp4_qkv_rope(
    const uint8_t *W0, float *Y0, int N0,
    const uint8_t *W1, float *Y1, int N1,
    const uint8_t *W2, float *Y2, int N2,
    const float *x, const float *ropecs, int pos, int hd, int K)
{
    if (K <= 0 || (K & 255) != 0 || hd <= 0 || (hd & 3) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    __shared__ float red[16];
    const int tid = (int)threadIdx.x;
    if (tid < 16)
        lut[tid] = nvfp4_nib_calc(tid);
    if (tid < 128)
        stab[tid] = nvfp4_ue4m3_calc(tid);
    __syncthreads();
    const int gbase = (int)blockIdx.x * 4;
    const uint8_t *W;
    float *Y;
    int rbase, lim, do_rope;
    if (gbase < N0) {
        W = W0; Y = Y0; rbase = gbase; lim = N0; do_rope = 1;
    } else if (W1 && gbase < N0 + N1) {
        W = W1; Y = Y1; rbase = gbase - N0; lim = N1; do_rope = 1;
    } else if (W2 && gbase < N0 + N1 + N2) {
        W = W2; Y = Y2; rbase = gbase - N0 - N1; lim = N2; do_rope = 0;
    } else {
        return;
    }
    if (rbase + 4 > lim)
        return;
    const int nb = K >> 6;
    const int rb = nb * 36;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int group = lane >> 3;
    const int word = lane & 7;
    const int sub = word >> 1;
    const int jbase = (word & 1) << 2;
    const uint8_t *R0 = W + (size_t)rbase * (size_t)rb;
    const uint8_t *R1 = R0 + rb;
    const uint8_t *R2 = R1 + rb;
    const uint8_t *R3 = R2 + rb;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int iters = nb >> 2;
    for (int t = w; t < iters; t += 4) {
        const int b = t << 2;
        const float4 *xb = (const float4 *)(x + (size_t)(b + group) * 64 +
                                            sub * 16 + jbase);
        float4 xl = xb[0];
        float4 xh = xb[2];
        const size_t off = (size_t)(b + group) * 36 + 4 + word * 4;
        const size_t soff = (size_t)(b + group) * 36 + sub;
        uint32_t qw0 = *(const uint32_t *)(R0 + off);
        uint32_t qw1 = *(const uint32_t *)(R1 + off);
        uint32_t qw2 = *(const uint32_t *)(R2 + off);
        uint32_t qw3 = *(const uint32_t *)(R3 + off);
        float sc0 = stab[(int)(R0[soff] & 127)];
        float sc1 = stab[(int)(R1[soff] & 127)];
        float sc2 = stab[(int)(R2[soff] & 127)];
        float sc3 = stab[(int)(R3[soff] & 127)];
        s0 += NV4DOT(sc0, qw0, xl, xh);
        s1 += NV4DOT(sc1, qw1, xl, xh);
        s2 += NV4DOT(sc2, qw2, xl, xh);
        s3 += NV4DOT(sc3, qw3, xl, xh);
    }
    for (int off = 16; off; off >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, off);
        s1 += __shfl_down_sync(0xffffffffu, s1, off);
        s2 += __shfl_down_sync(0xffffffffu, s2, off);
        s3 += __shfl_down_sync(0xffffffffu, s3, off);
    }
    if (lane == 0) {
        red[w * 4 + 0] = s0;
        red[w * 4 + 1] = s1;
        red[w * 4 + 2] = s2;
        red[w * 4 + 3] = s3;
    }
    __syncthreads();
    if (w == 0) {
        int li = lane & 3;
        float v = red[li] + red[4 + li] + red[8 + li] + red[12 + li];
        if (do_rope) {
            float pv = __shfl_xor_sync(0xffffffffu, v, 1);
            int j = (((rbase % hd) + li) >> 1);
            const float *cs = ropecs + (size_t)pos * (size_t)hd;
            float c = cs[j];
            float sn = cs[(hd >> 1) + j];
            float out = (li & 1) ? (pv * sn + v * c) : (v * c - pv * sn);
            if (lane < 4)
                Y[rbase + lane] = out;
        } else if (lane < 4) {
            Y[rbase + lane] = v;
        }
    }
}

__global__ void nvfp4_gemv_add_res_ss(const uint8_t *W, const float *x,
                                      float *yres, float *ssbuf, int N, int K)
{
    if (K <= 0 || (K & 255) != 0 || (N & 3) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    __shared__ float red[64];
    const int tid = (int)threadIdx.x;
    if (tid < 16)
        lut[tid] = nvfp4_nib_calc(tid);
    if (tid < 128)
        stab[tid] = nvfp4_ue4m3_calc(tid);
    __syncthreads();
    const int nb = K >> 6;
    const int rb = nb * 36;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int nw = (int)(blockDim.x >> 5);
    const int group = lane >> 3;
    const int word = lane & 7;
    const int sub = word >> 1;
    const int jbase = (word & 1) << 2;
    const int rbase = (int)blockIdx.x * 4;
    const uint8_t *R0 = W + (size_t)rbase * (size_t)rb;
    const uint8_t *R1 = R0 + rb;
    const uint8_t *R2 = R1 + rb;
    const uint8_t *R3 = R2 + rb;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int iters = nb >> 2;
    for (int t = w; t < iters; t += nw) {
        const int b = t << 2;
        const float4 *xb = (const float4 *)(x + (size_t)(b + group) * 64 +
                                            sub * 16 + jbase);
        float4 xl = xb[0];
        float4 xh = xb[2];
        const size_t off = (size_t)(b + group) * 36 + 4 + word * 4;
        const size_t soff = (size_t)(b + group) * 36 + sub;
        uint32_t qw0 = *(const uint32_t *)(R0 + off);
        uint32_t qw1 = *(const uint32_t *)(R1 + off);
        uint32_t qw2 = *(const uint32_t *)(R2 + off);
        uint32_t qw3 = *(const uint32_t *)(R3 + off);
        float sc0 = stab[(int)(R0[soff] & 127)];
        float sc1 = stab[(int)(R1[soff] & 127)];
        float sc2 = stab[(int)(R2[soff] & 127)];
        float sc3 = stab[(int)(R3[soff] & 127)];
        s0 += NV4DOT(sc0, qw0, xl, xh);
        s1 += NV4DOT(sc1, qw1, xl, xh);
        s2 += NV4DOT(sc2, qw2, xl, xh);
        s3 += NV4DOT(sc3, qw3, xl, xh);
    }
    for (int off = 16; off; off >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, off);
        s1 += __shfl_down_sync(0xffffffffu, s1, off);
        s2 += __shfl_down_sync(0xffffffffu, s2, off);
        s3 += __shfl_down_sync(0xffffffffu, s3, off);
    }
    if (lane == 0) {
        red[w * 4 + 0] = s0;
        red[w * 4 + 1] = s1;
        red[w * 4 + 2] = s2;
        red[w * 4 + 3] = s3;
    }
    __syncthreads();
    if (w == 0) {
        int li = lane & 3;
        float v = 0.0f;
        for (int k = 0; k < nw; k++)
            v += red[k * 4 + li];
        float out = v + yres[rbase + li];
        if (lane < 4)
            yres[rbase + lane] = out;
        float sq = out * out;
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        if (lane == 0)
            ssbuf[blockIdx.x] = sq;
    }
}

__global__ void nvfp4_gate_silu_norm(const uint8_t *Wg, const uint8_t *Wu,
                                     float *h, int N, const float *x,
                                     const float *gamma, float eps,
                                     const float *ssbuf, int K)
{
    if (K <= 0 || (K & 255) != 0 || (N & 3) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    __shared__ float red[32];
    __shared__ float nred[4];
    const int tid = (int)threadIdx.x;
    if (tid < 16)
        lut[tid] = nvfp4_nib_calc(tid);
    if (tid < 128)
        stab[tid] = nvfp4_ue4m3_calc(tid);
    const int npart = K >> 2;
    float ss = 0.0f;
    for (int i = tid; i < npart; i += 128)
        ss += ssbuf[i];
    for (int off = 16; off; off >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    if ((tid & 31) == 0)
        nred[tid >> 5] = ss;
    __syncthreads();
    const float inv = 1.0f / sqrtf((nred[0] + nred[1] + nred[2] + nred[3]) /
                                   (float)K + eps);
    const int nb = K >> 6;
    const int rb = nb * 36;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int group = lane >> 3;
    const int word = lane & 7;
    const int sub = word >> 1;
    const int jbase = (word & 1) << 2;
    const int rbase = (int)blockIdx.x * 4;
    const uint8_t *G0 = Wg + (size_t)rbase * (size_t)rb;
    const uint8_t *U0 = Wu + (size_t)rbase * (size_t)rb;
    const uint8_t *G1 = G0 + rb, *G2 = G0 + rb * 2, *G3 = G0 + rb * 3;
    const uint8_t *U1 = U0 + rb, *U2 = U0 + rb * 2, *U3 = U0 + rb * 3;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    const int iters = nb >> 2;
    for (int t = w; t < iters; t += 4) {
        const int b = t << 2;
        const size_t xoff = (size_t)(b + group) * 64 + sub * 16 + jbase;
        const float4 *xb = (const float4 *)(x + xoff);
        const float4 *gb = (const float4 *)(gamma + xoff);
        float4 xl = xb[0];
        float4 xh = xb[2];
        float4 gl = gb[0];
        float4 gh = gb[2];
        xl.x *= inv * gl.x; xl.y *= inv * gl.y;
        xl.z *= inv * gl.z; xl.w *= inv * gl.w;
        xh.x *= inv * gh.x; xh.y *= inv * gh.y;
        xh.z *= inv * gh.z; xh.w *= inv * gh.w;
        const size_t off = (size_t)(b + group) * 36 + 4 + word * 4;
        const size_t soff = (size_t)(b + group) * 36 + sub;
        {
            uint32_t q0 = *(const uint32_t *)(G0 + off);
            uint32_t q1 = *(const uint32_t *)(G1 + off);
            uint32_t q2 = *(const uint32_t *)(G2 + off);
            uint32_t q3 = *(const uint32_t *)(G3 + off);
            float c0 = stab[(int)(G0[soff] & 127)];
            float c1 = stab[(int)(G1[soff] & 127)];
            float c2 = stab[(int)(G2[soff] & 127)];
            float c3 = stab[(int)(G3[soff] & 127)];
            g0 += NV4DOT(c0, q0, xl, xh);
            g1 += NV4DOT(c1, q1, xl, xh);
            g2 += NV4DOT(c2, q2, xl, xh);
            g3 += NV4DOT(c3, q3, xl, xh);
        }
        {
            uint32_t q0 = *(const uint32_t *)(U0 + off);
            uint32_t q1 = *(const uint32_t *)(U1 + off);
            uint32_t q2 = *(const uint32_t *)(U2 + off);
            uint32_t q3 = *(const uint32_t *)(U3 + off);
            float c0 = stab[(int)(U0[soff] & 127)];
            float c1 = stab[(int)(U1[soff] & 127)];
            float c2 = stab[(int)(U2[soff] & 127)];
            float c3 = stab[(int)(U3[soff] & 127)];
            u0 += NV4DOT(c0, q0, xl, xh);
            u1 += NV4DOT(c1, q1, xl, xh);
            u2 += NV4DOT(c2, q2, xl, xh);
            u3 += NV4DOT(c3, q3, xl, xh);
        }
    }
    for (int off = 16; off; off >>= 1) {
        g0 += __shfl_down_sync(0xffffffffu, g0, off);
        g1 += __shfl_down_sync(0xffffffffu, g1, off);
        g2 += __shfl_down_sync(0xffffffffu, g2, off);
        g3 += __shfl_down_sync(0xffffffffu, g3, off);
        u0 += __shfl_down_sync(0xffffffffu, u0, off);
        u1 += __shfl_down_sync(0xffffffffu, u1, off);
        u2 += __shfl_down_sync(0xffffffffu, u2, off);
        u3 += __shfl_down_sync(0xffffffffu, u3, off);
    }
    if (lane == 0) {
        red[w * 8 + 0] = g0;
        red[w * 8 + 1] = g1;
        red[w * 8 + 2] = g2;
        red[w * 8 + 3] = g3;
        red[w * 8 + 4] = u0;
        red[w * 8 + 5] = u1;
        red[w * 8 + 6] = u2;
        red[w * 8 + 7] = u3;
    }
    __syncthreads();
    {
        int li = lane & 3;
        float sg = (red[li] + red[8 + li]) + (red[16 + li] + red[24 + li]);
        float su = (red[4 + li] + red[12 + li]) + (red[20 + li] + red[28 + li]);
        if (w == 0 && lane < 4)
            h[rbase + lane] = nv4_silu(sg) * su;
    }
}

/* Repacked NVFP4 layout (row = nb*4 scale bytes, then nb*32 qs bytes):
 * each row's 4-block chunk is a 128B aligned qs line and 16B scale word, so a
 * warp's load per row is one coalesced transaction. */








/* r4s4 with x staged once per block in shared memory. Per 64-element block:
 * [word*4+0..3] = xl, [32+word*4+0..3] = xh, stride 65 floats so scalar LDS
 * across all 32 lanes hits 32 distinct banks. K <= 8192. */


__global__ void nvfp4_gemv_r4s4b(const uint8_t *W, const float *x, float *y,
                              int N, int K, float wscale)
{
    if (K <= 0 || (K & 255) != 0 || (N & 3) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    __shared__ float red[64];
    const int tid = (int)threadIdx.x;
    if (tid < 16)
        lut[tid] = nvfp4_nib_calc(tid);
    if (tid < 128)
        stab[tid] = nvfp4_ue4m3_calc(tid);
    __syncthreads();
    const int nb = K >> 6;
    const int rb = nb * 36;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int nw = (int)(blockDim.x >> 5);
    const int group = lane >> 3;
    const int word = lane & 7;
    const int sub = word >> 1;
    const int jbase = (word & 1) << 2;
    const int rbase = (int)blockIdx.x * 4;
    const uint8_t *R0 = W + (size_t)rbase * (size_t)rb;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int iters = nb >> 2;
    for (int t = w; t < iters; t += nw) {
        const int b = t << 2;
        const int blk = b + group;
        const float4 *xb = (const float4 *)(x + (size_t)blk * 64 +
                                            sub * 16 + jbase);
        float4 xl = xb[0];
        float4 xh = xb[2];
        const size_t off = (size_t)blk * 36 + 4 + word * 4;
        const size_t soff = (size_t)blk * 36 + sub;
        const uint8_t *Rp = R0 + off;
        const uint8_t *Sp = R0 + soff;
        uint32_t q0 = *(const uint32_t *)(Rp); float c0 = stab[(int)(Sp[0] & 127)]; a0 += NV4DOT(c0, q0, xl, xh); Rp += rb; Sp += rb;
        uint32_t q1 = *(const uint32_t *)(Rp); float c1 = stab[(int)(Sp[0] & 127)]; a1 += NV4DOT(c1, q1, xl, xh); Rp += rb; Sp += rb;
        uint32_t q2 = *(const uint32_t *)(Rp); float c2 = stab[(int)(Sp[0] & 127)]; a2 += NV4DOT(c2, q2, xl, xh); Rp += rb; Sp += rb;
        uint32_t q3 = *(const uint32_t *)(Rp); float c3 = stab[(int)(Sp[0] & 127)]; a3 += NV4DOT(c3, q3, xl, xh); Rp += rb; Sp += rb;
    }
    for (int off = 16; off; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
        a3 += __shfl_down_sync(0xffffffffu, a3, off);
    }
    if (lane == 0) {
        red[w * 4 + 0] = a0;
        red[w * 4 + 1] = a1;
        red[w * 4 + 2] = a2;
        red[w * 4 + 3] = a3;
    }
    __syncthreads();
    {
        int li = lane & 3;
        float v = 0.0f;
        for (int k = 0; k < nw; k++)
            v += red[k * 4 + li];
        if (w == 0 && lane < 4)
            y[rbase + lane] = v * wscale;
    }
}



__global__ void nvfp4_gemv_flat4_b(const uint8_t *W0, float *Y0, int N0,
                                    const uint8_t *W1, float *Y1, int N1,
                                    const uint8_t *W2, float *Y2, int N2,
                                    const float *x, int K)
{
    if (K <= 0 || (K & 255) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    __shared__ float red[16];
    const int tid = (int)threadIdx.x;
    if (tid < 16)
        lut[tid] = nvfp4_nib_calc(tid);
    if (tid < 128)
        stab[tid] = nvfp4_ue4m3_calc(tid);
    __syncthreads();
    const int gbase = (int)blockIdx.x * 4;
    const uint8_t *W;
    float *Y;
    int rbase, lim;
    if (gbase < N0) {
        W = W0; Y = Y0; rbase = gbase; lim = N0;
    } else if (W1 && gbase < N0 + N1) {
        W = W1; Y = Y1; rbase = gbase - N0; lim = N1;
    } else if (W2 && gbase < N0 + N1 + N2) {
        W = W2; Y = Y2; rbase = gbase - N0 - N1; lim = N2;
    } else {
        return;
    }
    if (rbase + 4 > lim)
        return;
    const int nb = K >> 6;
    const int rb = nb * 36;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int group = lane >> 3;
    const int word = lane & 7;
    const int sub = word >> 1;
    const int jbase = (word & 1) << 2;
    const uint8_t *R0 = W + (size_t)rbase * (size_t)rb;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int iters = nb >> 2;
    for (int t = w; t < iters; t += 4) {
        const int b = t << 2;
        const int blk = b + group;
        const float4 *xb = (const float4 *)(x + (size_t)blk * 64 +
                                            sub * 16 + jbase);
        float4 xl = xb[0];
        float4 xh = xb[2];
        const size_t off = (size_t)blk * 36 + 4 + word * 4;
        const size_t soff = (size_t)blk * 36 + sub;
        const uint8_t *Rp = R0 + off;
        const uint8_t *Sp = R0 + soff;
        uint32_t q0 = *(const uint32_t *)(Rp); float c0 = stab[(int)(Sp[0] & 127)]; a0 += NV4DOT(c0, q0, xl, xh); Rp += rb; Sp += rb;
        uint32_t q1 = *(const uint32_t *)(Rp); float c1 = stab[(int)(Sp[0] & 127)]; a1 += NV4DOT(c1, q1, xl, xh); Rp += rb; Sp += rb;
        uint32_t q2 = *(const uint32_t *)(Rp); float c2 = stab[(int)(Sp[0] & 127)]; a2 += NV4DOT(c2, q2, xl, xh); Rp += rb; Sp += rb;
        uint32_t q3 = *(const uint32_t *)(Rp); float c3 = stab[(int)(Sp[0] & 127)]; a3 += NV4DOT(c3, q3, xl, xh); Rp += rb; Sp += rb;
    }
    for (int off = 16; off; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
        a3 += __shfl_down_sync(0xffffffffu, a3, off);
    }
    if (lane == 0) {
        red[w * 4 + 0] = a0;
        red[w * 4 + 1] = a1;
        red[w * 4 + 2] = a2;
        red[w * 4 + 3] = a3;
    }
    __syncthreads();
    {
        int li = lane & 3;
        float v = red[li] + red[4 + li] + red[8 + li] + red[12 + li];
        if (w == 0 && lane < 4)
            Y[rbase + lane] = v;
    }
}

__global__ void nvfp4_qkv_rope_b(
    const uint8_t *W0, float *Y0, int N0,
    const uint8_t *W1, float *Y1, int N1,
    const uint8_t *W2, float *Y2, int N2,
    const float *x, const float *ropecs, int pos, int hd, int K)
{
    if (K <= 0 || (K & 255) != 0 || hd <= 0 || (hd & 3) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    __shared__ float red[16];
    const int tid = (int)threadIdx.x;
    if (tid < 16)
        lut[tid] = nvfp4_nib_calc(tid);
    if (tid < 128)
        stab[tid] = nvfp4_ue4m3_calc(tid);
    __syncthreads();
    const int gbase = (int)blockIdx.x * 4;
    const uint8_t *W;
    float *Y;
    int rbase, lim, do_rope;
    if (gbase < N0) {
        W = W0; Y = Y0; rbase = gbase; lim = N0; do_rope = 1;
    } else if (W1 && gbase < N0 + N1) {
        W = W1; Y = Y1; rbase = gbase - N0; lim = N1; do_rope = 1;
    } else if (W2 && gbase < N0 + N1 + N2) {
        W = W2; Y = Y2; rbase = gbase - N0 - N1; lim = N2; do_rope = 0;
    } else {
        return;
    }
    if (rbase + 4 > lim)
        return;
    const int nb = K >> 6;
    const int rb = nb * 36;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int group = lane >> 3;
    const int word = lane & 7;
    const int sub = word >> 1;
    const int jbase = (word & 1) << 2;
    const uint8_t *R0 = W + (size_t)rbase * (size_t)rb;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const int iters = nb >> 2;
    for (int t = w; t < iters; t += 4) {
        const int b = t << 2;
        const int blk = b + group;
        const float4 *xb = (const float4 *)(x + (size_t)blk * 64 +
                                            sub * 16 + jbase);
        float4 xl = xb[0];
        float4 xh = xb[2];
        const size_t off = (size_t)blk * 36 + 4 + word * 4;
        const size_t soff = (size_t)blk * 36 + sub;
        const uint8_t *Rp = R0 + off;
        const uint8_t *Sp = R0 + soff;
        uint32_t q0 = *(const uint32_t *)(Rp); float c0 = stab[(int)(Sp[0] & 127)]; a0 += NV4DOT(c0, q0, xl, xh); Rp += rb; Sp += rb;
        uint32_t q1 = *(const uint32_t *)(Rp); float c1 = stab[(int)(Sp[0] & 127)]; a1 += NV4DOT(c1, q1, xl, xh); Rp += rb; Sp += rb;
        uint32_t q2 = *(const uint32_t *)(Rp); float c2 = stab[(int)(Sp[0] & 127)]; a2 += NV4DOT(c2, q2, xl, xh); Rp += rb; Sp += rb;
        uint32_t q3 = *(const uint32_t *)(Rp); float c3 = stab[(int)(Sp[0] & 127)]; a3 += NV4DOT(c3, q3, xl, xh); Rp += rb; Sp += rb;
    }
    for (int off = 16; off; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
        a3 += __shfl_down_sync(0xffffffffu, a3, off);
    }
    if (lane == 0) {
        red[w * 4 + 0] = a0;
        red[w * 4 + 1] = a1;
        red[w * 4 + 2] = a2;
        red[w * 4 + 3] = a3;
    }
    __syncthreads();
    if (w == 0) {
        int li = lane & 3;
        float v = red[li] + red[4 + li] + red[8 + li] + red[12 + li];
        if (do_rope) {
            float pv = __shfl_xor_sync(0xffffffffu, v, 1);
            int j = (((rbase % hd) + li) >> 1);
            const float *cs = ropecs + (size_t)pos * (size_t)hd;
            float c = cs[j];
            float sn = cs[(hd >> 1) + j];
            float out = (li & 1) ? (pv * sn + v * c) : (v * c - pv * sn);
            if (lane < 4)
                Y[rbase + lane] = out;
        } else if (lane < 4) {
            Y[rbase + lane] = v;
        }
    }
}

__global__ void nvfp4_gemm_bt(const uint8_t *W, const float *X, float *Y,
                              int N, int K, int T)
{
    if (K <= 0 || (K & 255) != 0 || (N & 3) != 0)
        return;
    __shared__ float lut[16];
    __shared__ float stab[128];
    __shared__ float red[128];
    const int tid = (int)threadIdx.x;
    if (tid < 16)
        lut[tid] = nvfp4_nib_calc(tid);
    if (tid < 128)
        stab[tid] = nvfp4_ue4m3_calc(tid);
    __syncthreads();
    const int tb = (int)blockIdx.y * 8;
    const int nb = K >> 6;
    const int rb = nb * 36;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int group = lane >> 3;
    const int word = lane & 7;
    const int sub = word >> 1;
    const int jbase = (word & 1) << 2;
    const int rbase = (int)blockIdx.x * 4;
    const uint8_t *R0 = W + (size_t)rbase * (size_t)rb;
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f, a04 = 0.0f, a05 = 0.0f, a06 = 0.0f, a07 = 0.0f, a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f, a16 = 0.0f, a17 = 0.0f, a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f, a24 = 0.0f, a25 = 0.0f, a26 = 0.0f, a27 = 0.0f, a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f, a34 = 0.0f, a35 = 0.0f, a36 = 0.0f, a37 = 0.0f;
    const int iters = nb >> 2;
    for (int t = w; t < iters; t += 4) {
        const int b = t << 2;
        const int blk = b + group;
        const size_t off = (size_t)blk * 36 + 4 + word * 4;
        const size_t soff = (size_t)blk * 36 + sub;
        const uint8_t *Rp = R0 + off;
        const uint8_t *Sp = R0 + soff;
        uint32_t q0 = *(const uint32_t *)(Rp); float c0 = stab[(int)(Sp[0] & 127)]; Rp += rb; Sp += rb;
        uint32_t q1 = *(const uint32_t *)(Rp); float c1 = stab[(int)(Sp[0] & 127)]; Rp += rb; Sp += rb;
        uint32_t q2 = *(const uint32_t *)(Rp); float c2 = stab[(int)(Sp[0] & 127)]; Rp += rb; Sp += rb;
        uint32_t q3 = *(const uint32_t *)(Rp); float c3 = stab[(int)(Sp[0] & 127)];
        if (tb + 0 < T) {
            const float4 *xb = (const float4 *)(X + (size_t)(tb + 0) * (size_t)K + (size_t)blk * 64 + sub * 16 + jbase);
            float4 xl = xb[0];
            float4 xh = xb[2];
            a00 += NV4DOT(c0, q0, xl, xh);
            a10 += NV4DOT(c1, q1, xl, xh);
            a20 += NV4DOT(c2, q2, xl, xh);
            a30 += NV4DOT(c3, q3, xl, xh);
        }
        if (tb + 1 < T) {
            const float4 *xb = (const float4 *)(X + (size_t)(tb + 1) * (size_t)K + (size_t)blk * 64 + sub * 16 + jbase);
            float4 xl = xb[0];
            float4 xh = xb[2];
            a01 += NV4DOT(c0, q0, xl, xh);
            a11 += NV4DOT(c1, q1, xl, xh);
            a21 += NV4DOT(c2, q2, xl, xh);
            a31 += NV4DOT(c3, q3, xl, xh);
        }
        if (tb + 2 < T) {
            const float4 *xb = (const float4 *)(X + (size_t)(tb + 2) * (size_t)K + (size_t)blk * 64 + sub * 16 + jbase);
            float4 xl = xb[0];
            float4 xh = xb[2];
            a02 += NV4DOT(c0, q0, xl, xh);
            a12 += NV4DOT(c1, q1, xl, xh);
            a22 += NV4DOT(c2, q2, xl, xh);
            a32 += NV4DOT(c3, q3, xl, xh);
        }
        if (tb + 3 < T) {
            const float4 *xb = (const float4 *)(X + (size_t)(tb + 3) * (size_t)K + (size_t)blk * 64 + sub * 16 + jbase);
            float4 xl = xb[0];
            float4 xh = xb[2];
            a03 += NV4DOT(c0, q0, xl, xh);
            a13 += NV4DOT(c1, q1, xl, xh);
            a23 += NV4DOT(c2, q2, xl, xh);
            a33 += NV4DOT(c3, q3, xl, xh);
        }
        if (tb + 4 < T) {
            const float4 *xb = (const float4 *)(X + (size_t)(tb + 4) * (size_t)K + (size_t)blk * 64 + sub * 16 + jbase);
            float4 xl = xb[0];
            float4 xh = xb[2];
            a04 += NV4DOT(c0, q0, xl, xh);
            a14 += NV4DOT(c1, q1, xl, xh);
            a24 += NV4DOT(c2, q2, xl, xh);
            a34 += NV4DOT(c3, q3, xl, xh);
        }
        if (tb + 5 < T) {
            const float4 *xb = (const float4 *)(X + (size_t)(tb + 5) * (size_t)K + (size_t)blk * 64 + sub * 16 + jbase);
            float4 xl = xb[0];
            float4 xh = xb[2];
            a05 += NV4DOT(c0, q0, xl, xh);
            a15 += NV4DOT(c1, q1, xl, xh);
            a25 += NV4DOT(c2, q2, xl, xh);
            a35 += NV4DOT(c3, q3, xl, xh);
        }
        if (tb + 6 < T) {
            const float4 *xb = (const float4 *)(X + (size_t)(tb + 6) * (size_t)K + (size_t)blk * 64 + sub * 16 + jbase);
            float4 xl = xb[0];
            float4 xh = xb[2];
            a06 += NV4DOT(c0, q0, xl, xh);
            a16 += NV4DOT(c1, q1, xl, xh);
            a26 += NV4DOT(c2, q2, xl, xh);
            a36 += NV4DOT(c3, q3, xl, xh);
        }
        if (tb + 7 < T) {
            const float4 *xb = (const float4 *)(X + (size_t)(tb + 7) * (size_t)K + (size_t)blk * 64 + sub * 16 + jbase);
            float4 xl = xb[0];
            float4 xh = xb[2];
            a07 += NV4DOT(c0, q0, xl, xh);
            a17 += NV4DOT(c1, q1, xl, xh);
            a27 += NV4DOT(c2, q2, xl, xh);
            a37 += NV4DOT(c3, q3, xl, xh);
        }
    }
    for (int off = 16; off; off >>= 1) {
        a00 += __shfl_down_sync(0xffffffffu, a00, off);
        a01 += __shfl_down_sync(0xffffffffu, a01, off);
        a02 += __shfl_down_sync(0xffffffffu, a02, off);
        a03 += __shfl_down_sync(0xffffffffu, a03, off);
        a04 += __shfl_down_sync(0xffffffffu, a04, off);
        a05 += __shfl_down_sync(0xffffffffu, a05, off);
        a06 += __shfl_down_sync(0xffffffffu, a06, off);
        a07 += __shfl_down_sync(0xffffffffu, a07, off);
        a10 += __shfl_down_sync(0xffffffffu, a10, off);
        a11 += __shfl_down_sync(0xffffffffu, a11, off);
        a12 += __shfl_down_sync(0xffffffffu, a12, off);
        a13 += __shfl_down_sync(0xffffffffu, a13, off);
        a14 += __shfl_down_sync(0xffffffffu, a14, off);
        a15 += __shfl_down_sync(0xffffffffu, a15, off);
        a16 += __shfl_down_sync(0xffffffffu, a16, off);
        a17 += __shfl_down_sync(0xffffffffu, a17, off);
        a20 += __shfl_down_sync(0xffffffffu, a20, off);
        a21 += __shfl_down_sync(0xffffffffu, a21, off);
        a22 += __shfl_down_sync(0xffffffffu, a22, off);
        a23 += __shfl_down_sync(0xffffffffu, a23, off);
        a24 += __shfl_down_sync(0xffffffffu, a24, off);
        a25 += __shfl_down_sync(0xffffffffu, a25, off);
        a26 += __shfl_down_sync(0xffffffffu, a26, off);
        a27 += __shfl_down_sync(0xffffffffu, a27, off);
        a30 += __shfl_down_sync(0xffffffffu, a30, off);
        a31 += __shfl_down_sync(0xffffffffu, a31, off);
        a32 += __shfl_down_sync(0xffffffffu, a32, off);
        a33 += __shfl_down_sync(0xffffffffu, a33, off);
        a34 += __shfl_down_sync(0xffffffffu, a34, off);
        a35 += __shfl_down_sync(0xffffffffu, a35, off);
        a36 += __shfl_down_sync(0xffffffffu, a36, off);
        a37 += __shfl_down_sync(0xffffffffu, a37, off);
    }
    if (lane == 0) {
        red[w * 32 + 0] = a00;
        red[w * 32 + 1] = a01;
        red[w * 32 + 2] = a02;
        red[w * 32 + 3] = a03;
        red[w * 32 + 4] = a04;
        red[w * 32 + 5] = a05;
        red[w * 32 + 6] = a06;
        red[w * 32 + 7] = a07;
        red[w * 32 + 8] = a10;
        red[w * 32 + 9] = a11;
        red[w * 32 + 10] = a12;
        red[w * 32 + 11] = a13;
        red[w * 32 + 12] = a14;
        red[w * 32 + 13] = a15;
        red[w * 32 + 14] = a16;
        red[w * 32 + 15] = a17;
        red[w * 32 + 16] = a20;
        red[w * 32 + 17] = a21;
        red[w * 32 + 18] = a22;
        red[w * 32 + 19] = a23;
        red[w * 32 + 20] = a24;
        red[w * 32 + 21] = a25;
        red[w * 32 + 22] = a26;
        red[w * 32 + 23] = a27;
        red[w * 32 + 24] = a30;
        red[w * 32 + 25] = a31;
        red[w * 32 + 26] = a32;
        red[w * 32 + 27] = a33;
        red[w * 32 + 28] = a34;
        red[w * 32 + 29] = a35;
        red[w * 32 + 30] = a36;
        red[w * 32 + 31] = a37;
    }
    __syncthreads();
    {
        int idx = tid & 31;
        if (tid < 32) {
            int row = idx >> 3;
            int tok = idx & 7;
            float v = (red[idx] + red[32 + idx]) + (red[64 + idx] + red[96 + idx]);
            if (tb + tok < T)
                Y[(size_t)(tb + tok) * (size_t)N + rbase + row] = v;
        }
    }
}

__global__ void nvfp4_prefill_rope_kv(float *q, const float *kt, const float *vt,
                                      float *kc, float *vc, const float *ropecs,
                                      int T, int pos0, int heads, int kvh, int hd)
{
    const int t = (int)blockIdx.x;
    if (t >= T || hd != 64)
        return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pos = pos0 + t;
    const float *cs = ropecs + (size_t)pos * 64;
    const int qd = heads * 64;
    const int kvd = kvh * 64;
    for (int h = warp; h < heads; h += 4) {
        float *p = q + (size_t)t * (size_t)qd + (size_t)h * 64 + 2 * lane;
        float x0 = p[0], x1 = p[1];
        float c = cs[lane], sn = cs[32 + lane];
        p[0] = x0 * c - x1 * sn;
        p[1] = x1 * c + x0 * sn;
    }
    float *kcrow = kc + (size_t)pos * (size_t)kvd;
    float *vcrow = vc + (size_t)pos * (size_t)kvd;
    for (int h = warp; h < kvh; h += 4) {
        const float *kp = kt + (size_t)t * (size_t)kvd + (size_t)h * 64 + 2 * lane;
        float x0 = kp[0], x1 = kp[1];
        float c = cs[lane], sn = cs[32 + lane];
        kcrow[(size_t)h * 64 + 2 * lane] = x0 * c - x1 * sn;
        kcrow[(size_t)h * 64 + 2 * lane + 1] = x1 * c + x0 * sn;
    }
    for (int i = tid; i < kvd; i += 128)
        vcrow[i] = vt[(size_t)t * (size_t)kvd + i];
}

__global__ void nvfp4_prefill_attn(const float *q, const float *kc, const float *vc,
                                   float *out, int T, int pos0, int heads, int kvh,
                                   int hd, float scale)
{
    (void)hd;
    const int g = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    if (g >= kvh || t >= T)
        return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int h = g * 4 + warp;
    if (h >= heads)
        return;
    const int qd = heads * 64;
    const int kvd = kvh * 64;
    const float *qp = q + (size_t)t * (size_t)qd + (size_t)h * 64;
    float q0 = qp[lane];
    float q1 = qp[lane + 32];
    float o0 = 0.0f, o1 = 0.0f;
    float m = -1e30f, l = 0.0f;
    const int seq = pos0 + t + 1;
    for (int p = 0; p < seq; p++) {
        const float *kp = kc + (size_t)p * (size_t)kvd + (size_t)g * 64;
        float dot = q0 * kp[lane] + q1 * kp[lane + 32];
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        dot *= scale;
        float nm = m > dot ? m : dot;
        float a = expf(m - nm);
        float b = expf(dot - nm);
        l = l * a + b;
        const float *vp = vc + (size_t)p * (size_t)kvd + (size_t)g * 64;
        o0 = o0 * a + b * vp[lane];
        o1 = o1 * a + b * vp[lane + 32];
        m = nm;
    }
    float inv = 1.0f / l;
    float *op = out + (size_t)t * (size_t)qd + (size_t)h * 64;
    op[lane] = o0 * inv;
    op[lane + 32] = o1 * inv;
}

__global__ void nvfp4_copy_f32(float *dst, const float *src, int n)
{
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += (int)(blockDim.x * gridDim.x))
        dst[i] = src[i];
}

/* Warp-per-row NVFP4 GEMV with shared-X tiling. Block = 16 warps (16 rows);
 * a 128-column X tile for up to 8 tokens is staged in shared memory in a
 * conflict-free permuted layout and broadcast-read by every row warp. */

/* Decode NVFP4 GEMV: one warp per row, block = 8 warps, 512-column X tiles
 * staged in 2KB shared; all 8 weight blocks of the tile are prefetched before
 * the dot products so each warp keeps 16 loads in flight. */


/* Decode NVFP4 GEMV: one warp per row, block = 8 warps; x staged in shared
 * per 512-column tile in a 32-bank conflict-free layout; weight reads use the
 * same 4-block/8-qword coalesced pattern as r4s4. */

/* Batched NVFP4 GEMM for prefill: warp-per-row, block = 16 warps (16 rows).
 * Each 256-column X tile for up to 8 tokens is staged in shared memory (4.16KB,
 * conflict-free layout) and reused by all 16 row warps, cutting X traffic 4x
 * versus row-block kernels. Weight reads use the coalesced 4-block pattern. */

/* Batched NVFP4 GEMM: 4 rows/block, 8 warps in two 4-warp K-split groups,
 * each group computes 4 of the 8 token slots (16 accumulators/thread). */

/* Prefill NVFP4 GEMM with FP16 activations: same 4-row/8-token layout as
 * nvfp4_gemm_bt, but X is stored as IEEE half so per-block X traffic halves. */



/* Batched NVFP4 GEMM: 4 rows/block, 16 warps in four 4-warp K-split groups,
 * each group computes 2 of the 8 token slots (8 accumulators/thread). */





/* ---- native NVFP4 tensor-core path (sm_121a OMMA.SF.16864) -------------- *
 * Weights and activations share the GGML NVFP4 block layout (36 B = 4 UE4M3
 * sub-block scales + 32 packed E2M1 bytes per 64 weights).  The hardware
 * instruction m16n8k64 consumes one 64-weight block per 16-row group and 8
 * token columns directly; per-lane fragments load raw 32-bit words with no
 * nibble reshuffling because the byte order of the block matches the OMMA
 * A/B register layout (nibble n of lane t, half h is weight/half-select
 * (t&1), subgroup 2h+(t>>1), word offset (t&1)).  C stays zero (RZ) and the
 * FP32 accumulation is added outside; K is split over 4 warps per block and
 * reduced through shared memory. */

__device__ static inline uint32_t nvfp4_e2m1_enc(float v)
{
    float a = fabsf(v);
    uint32_t s = (v < 0.0f) ? 8u : 0u;
    uint32_t ms = 0u;
    if (a >= 0.25f) ms = 1u;
    if (a >= 0.75f) ms = 2u;
    uint32_t u = __float_as_uint(a) + 0x00200000u;
    int mbig = (int)(u >> 22) - 252;
    uint32_t mb = (uint32_t)((mbig > 7) ? 7 : mbig);
    uint32_t mag = (a >= 1.0f) ? mb : ms;
    return s | (mag & 7u);
}

__device__ static inline float nvfp4_ue4m3_dec(uint32_t b)
{
    b &= 0x7fu;
    uint32_t e = b >> 3;
    uint32_t m = b & 7u;
    if (e == 0u) return (float)m * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ static inline uint32_t nvfp4_ue4m3_enc(float s)
{
    if (!(s > 0.0f)) return 0u;
    if (s > 448.0f) return 0x7eu;
    if (s < 0.015625f) {
        int m = __float2int_rn(s * 512.0f);
        if (m < 0) m = 0;
        if (m > 7) m = 7;
        return (uint32_t)m;
    }
    uint32_t u = __float_as_uint(s) + 0x00080000u;
    uint32_t code = (u >> 20) - 0x3c0u;
    return (code > 0x7eu) ? 0x7eu : code;
}

/* Quantize 16 contiguous floats (one NVFP4 sub-block) into 1 scale byte and
 * 8 packed nibble bytes.  Four float4 loads, branchless E2M1 encode. */
__device__ static inline void nvfp4_quant_sub(const float *xs,
                                              uint32_t *sc_out,
                                              uint32_t *w0, uint32_t *w1)
{
    const float4 *p = (const float4 *)xs;
    float4 a = p[0], b = p[1], c = p[2], d = p[3];
    float m0 = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)),
                     fmaxf(fabsf(a.z), fabsf(a.w)));
    float m1 = fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)),
                     fmaxf(fabsf(b.z), fabsf(b.w)));
    float m2 = fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)),
                     fmaxf(fabsf(c.z), fabsf(c.w)));
    float m3 = fmaxf(fmaxf(fabsf(d.x), fabsf(d.y)),
                     fmaxf(fabsf(d.z), fabsf(d.w)));
    float amax = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    uint32_t sb = nvfp4_ue4m3_enc(amax * (1.0f / 6.0f));
    float sv = nvfp4_ue4m3_dec(sb);
    float inv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
    inv *= 1.0f;
    uint32_t q0 = nvfp4_e2m1_enc(a.x * inv);
    uint32_t q1 = nvfp4_e2m1_enc(a.y * inv);
    uint32_t q2 = nvfp4_e2m1_enc(a.z * inv);
    uint32_t q3 = nvfp4_e2m1_enc(a.w * inv);
    uint32_t q4 = nvfp4_e2m1_enc(b.x * inv);
    uint32_t q5 = nvfp4_e2m1_enc(b.y * inv);
    uint32_t q6 = nvfp4_e2m1_enc(b.z * inv);
    uint32_t q7 = nvfp4_e2m1_enc(b.w * inv);
    uint32_t r0 = nvfp4_e2m1_enc(c.x * inv);
    uint32_t r1 = nvfp4_e2m1_enc(c.y * inv);
    uint32_t r2 = nvfp4_e2m1_enc(c.z * inv);
    uint32_t r3 = nvfp4_e2m1_enc(c.w * inv);
    uint32_t r4 = nvfp4_e2m1_enc(d.x * inv);
    uint32_t r5 = nvfp4_e2m1_enc(d.y * inv);
    uint32_t r6 = nvfp4_e2m1_enc(d.z * inv);
    uint32_t r7 = nvfp4_e2m1_enc(d.w * inv);
    uint32_t p0 = q0 | (r0 << 4);
    uint32_t p1 = q1 | (r1 << 4);
    uint32_t p2 = q2 | (r2 << 4);
    uint32_t p3 = q3 | (r3 << 4);
    uint32_t p4 = q4 | (r4 << 4);
    uint32_t p5 = q5 | (r5 << 4);
    uint32_t p6 = q6 | (r6 << 4);
    uint32_t p7 = q7 | (r7 << 4);
    *sc_out = sb;
    *w0 = (p0 & 255u) | ((p1 & 255u) << 8) |
          ((p2 & 255u) << 16) | ((p3 & 255u) << 24);
    *w1 = (p4 & 255u) | ((p5 & 255u) << 8) |
          ((p6 & 255u) << 16) | ((p7 & 255u) << 24);
}

/* Quantize fp32 rows [T][K] to NVFP4 blocks [T][(K/64)*36].  One warp
 * handles eight 64-weight blocks: four lanes per block, one sub-block each
 * (16 weights); lane kb==0 gathers the four scale bytes with shfl_down. */
__device__ static inline void nvfp4_quant_sub4(float4 a, float4 b,
                                                float4 c, float4 d,
                                                uint32_t *sc_out,
                                                uint32_t *w0, uint32_t *w1)
{
    float m0 = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)),
                     fmaxf(fabsf(a.z), fabsf(a.w)));
    float m1 = fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)),
                     fmaxf(fabsf(b.z), fabsf(b.w)));
    float m2 = fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)),
                     fmaxf(fabsf(c.z), fabsf(c.w)));
    float m3 = fmaxf(fmaxf(fabsf(d.x), fabsf(d.y)),
                     fmaxf(fabsf(d.z), fabsf(d.w)));
    float amax = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    uint32_t sb = nvfp4_ue4m3_enc(amax * (1.0f / 6.0f));
    float sv = nvfp4_ue4m3_dec(sb);
    float inv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
    uint32_t q0 = nvfp4_e2m1_enc(a.x * inv);
    uint32_t q1 = nvfp4_e2m1_enc(a.y * inv);
    uint32_t q2 = nvfp4_e2m1_enc(a.z * inv);
    uint32_t q3 = nvfp4_e2m1_enc(a.w * inv);
    uint32_t q4 = nvfp4_e2m1_enc(b.x * inv);
    uint32_t q5 = nvfp4_e2m1_enc(b.y * inv);
    uint32_t q6 = nvfp4_e2m1_enc(b.z * inv);
    uint32_t q7 = nvfp4_e2m1_enc(b.w * inv);
    uint32_t r0 = nvfp4_e2m1_enc(c.x * inv);
    uint32_t r1 = nvfp4_e2m1_enc(c.y * inv);
    uint32_t r2 = nvfp4_e2m1_enc(c.z * inv);
    uint32_t r3 = nvfp4_e2m1_enc(c.w * inv);
    uint32_t r4 = nvfp4_e2m1_enc(d.x * inv);
    uint32_t r5 = nvfp4_e2m1_enc(d.y * inv);
    uint32_t r6 = nvfp4_e2m1_enc(d.z * inv);
    uint32_t r7 = nvfp4_e2m1_enc(d.w * inv);
    uint32_t p0 = q0 | (r0 << 4);
    uint32_t p1 = q1 | (r1 << 4);
    uint32_t p2 = q2 | (r2 << 4);
    uint32_t p3 = q3 | (r3 << 4);
    uint32_t p4 = q4 | (r4 << 4);
    uint32_t p5 = q5 | (r5 << 4);
    uint32_t p6 = q6 | (r6 << 4);
    uint32_t p7 = q7 | (r7 << 4);
    *sc_out = sb;
    *w0 = (p0 & 255u) | ((p1 & 255u) << 8) |
          ((p2 & 255u) << 16) | ((p3 & 255u) << 24);
    *w1 = (p4 & 255u) | ((p5 & 255u) << 8) |
          ((p6 & 255u) << 16) | ((p7 & 255u) << 24);
}

__global__ void nvfp4_quant_rows(const float *X, uint32_t *Q, int T, int K)
{
    int nb = K >> 6;
    int tok = (int)blockIdx.x;
    if (tok >= T) return;
    int lane = (int)threadIdx.x & 31;
    int kb = lane & 3;
    int qraw = (int)blockIdx.y * 8 + (lane >> 2);
    int real = qraw < nb;
    int q = real ? qraw : (nb - 1);
    const float *xs = X + (size_t)tok * (size_t)K +
                      (size_t)q * 64 + (size_t)kb * 16;
    uint32_t sb, w0, w1;
    nvfp4_quant_sub(xs, &sb, &w0, &w1);
    uint32_t s1 = __shfl_down_sync(0xffffffffu, sb, 1);
    uint32_t s2 = __shfl_down_sync(0xffffffffu, sb, 2);
    uint32_t s3 = __shfl_down_sync(0xffffffffu, sb, 3);
    if (real) {
        uint32_t *dst = Q + ((size_t)tok * (size_t)nb + (size_t)q) * 10;
        uint32_t di = (uint32_t)((kb & 1) * 6 + (kb >> 1));
        dst[di] = w0;
        dst[di + ((kb & 1) ? 2 : 4)] = w1;
        if (kb == 0)
            dst[2] = (sb & 127u) | ((s1 & 127u) << 8) |
                     ((s2 & 127u) << 16) | ((s3 & 127u) << 24);
    }
}

#define NV4_OMMA(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb) do { \
    uint16_t _z = 0; \
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, {%14}, {%15,%16}, {%17}, {%18,%19};" \
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) \
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), \
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f), \
          "r"(sfa), "h"(_z), "h"(_z), "r"(sfb), "h"(_z), "h"(_z)); \
} while (0)

/* One NVFP4 matrix against pre-quantized activations Xq ([T][(K/64)*36]).
 * 16 rows x 8 tokens per block, 4 warps splitting K. */
__global__ void nvfp4_gemm_omma(const uint8_t *W, float *Y, int N,
                                const uint8_t *Xq, int K, int T)
{
    if (K <= 0 || (K & 255) != 0) return;
    int nb = K >> 6;
    size_t rb = (size_t)nb * 40;
    int tid = (int)threadIdx.x;
    int w = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int rbase = (int)blockIdx.x * 16;
    int tb = (int)blockIdx.y * 8;
    int tokr = tb + g;
    int tokc = (tokr < T) ? tokr : 0;
    const uint8_t *Abase = W + ((size_t)(rbase >> 4) * (size_t)nb +
                                (size_t)w) * 576u;
    const uint8_t *Aptr = Abase + (size_t)lane * 16;
    const uint8_t *Asf = Abase + 512 + (size_t)(g + ((t & 1) << 3)) * 4;
    const uint8_t *Bbase = Xq + (size_t)tokc * rb + (size_t)w * 40;
    const uint8_t *Bp = Bbase + (t ? (size_t)(8 + t * 8) : 0u);
    int iters = nb >> 3;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    __shared__ float red[8 * 128];
    for (int it = 0; it < iters; it++) {
        uint4 av = *(const uint4 *)(Aptr);
        uint32_t sfa = *(const uint32_t *)(Asf);
        uint2 bv = *(const uint2 *)(Bp);
        uint32_t sfb = *(const uint32_t *)(Bp + 8);
        sfa &= 0x7f7f7f7fu; sfb &= 0x7f7f7f7fu;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        NV4_OMMA(q0, q1, q2, q3, av.x, av.y, av.z, av.w,
                 bv.x, bv.y, sfa, sfb);
        acc0 += q0; acc1 += q1; acc2 += q2; acc3 += q3;
        Aptr += 4608; Asf += 4608; Bp += 320;
    }
    red[w * 128 + lane * 4 + 0] = acc0;
    red[w * 128 + lane * 4 + 1] = acc1;
    red[w * 128 + lane * 4 + 2] = acc2;
    red[w * 128 + lane * 4 + 3] = acc3;
    __syncthreads();
    if (tid < 128) {
        int idx = tid;
        int ln = idx >> 2;
        int jj = idx & 3;
        int row = (ln >> 2) + ((jj >> 1) << 3);
        int col = ((ln & 3) << 1) + (jj & 1);
        float v0 = (red[0 * 128 + idx] + red[1 * 128 + idx]) +
                   (red[2 * 128 + idx] + red[3 * 128 + idx]);
        float v1 = (red[4 * 128 + idx] + red[5 * 128 + idx]) +
                   (red[6 * 128 + idx] + red[7 * 128 + idx]);
        float v = v0 + v1;
        int tok = tb + col;
        int r = rbase + row;
        if (r < N && tok < T)
            Y[(size_t)tok * (size_t)N + (size_t)r] = v;
    }
}

/* Fused gate+up GEMM + SwiGLU for pre-quantized Xq: one launch writes
 * h[tok][row] = silu(gate)*up for FF rows x 8 tokens (4 warps K-split). */
__global__ void nvfp4_ffn_gate_up_silu(const uint8_t *Wg, const uint8_t *Wu,
                                       const uint8_t *Xq, float *Hb,
                                       int N, int K, int T)
{
    if (K <= 0 || (K & 255) != 0) return;
    int nb = K >> 6;
    size_t rb = (size_t)nb * 40;
    int tid = (int)threadIdx.x;
    int w = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int rbase = (int)blockIdx.x * 16;
    int rowg = rbase + g;
    int rowh = rbase + g + 8;
    int tb = (int)blockIdx.y * 8;
    int kb0 = t >> 1;
    int woff = (t & 1) * 4;
    int o0 = 4 + kb0 * 8 + woff;
    int tokr = tb + g;
    int tokc = (tokr < T) ? tokr : 0;
    const uint8_t *Agb = Wg + (size_t)blockIdx.x * (size_t)nb * 576u +
                         (size_t)w * 576u;
    const uint8_t *Aub = Wu + (size_t)blockIdx.x * (size_t)nb * 576u +
                         (size_t)w * 576u;
    const uint8_t *Agp = Agb + (size_t)lane * 16;
    const uint8_t *Aup = Aub + (size_t)lane * 16;
    const uint8_t *Asf_g = Agb + 512 + (size_t)(g + ((t & 1) << 3)) * 4;
    const uint8_t *Asf_u = Aub + 512 + (size_t)(g + ((t & 1) << 3)) * 4;
    const uint8_t *Bbase = Xq + (size_t)tokc * rb + (size_t)w * 40;
    const uint8_t *Bp = Bbase + (t ? (size_t)(8 + t * 8) : 0u);
    int iters = nb >> 2;
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    __shared__ float red[4 * 2 * 128];
    for (int it = 0; it < iters; it++) {
        uint4 av = *(const uint4 *)(Agp);
        uint4 uv = *(const uint4 *)(Aup);
        uint32_t sfa = *(const uint32_t *)(Asf_g);
        uint32_t sfu = *(const uint32_t *)(Asf_u);
        uint2 bv = *(const uint2 *)(Bp);
        uint32_t bf0 = bv.x, bf1 = bv.y;
        uint32_t sfb = *(const uint32_t *)(Bp + 8);
        sfa &= 0x7f7f7f7fu;
        sfu &= 0x7f7f7f7fu;
        sfb &= 0x7f7f7f7fu;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        NV4_OMMA(q0, q1, q2, q3, av.x, av.y, av.z, av.w, bf0, bf1, sfa, sfb);
        ag0 += q0; ag1 += q1; ag2 += q2; ag3 += q3;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        NV4_OMMA(p0, p1, p2, p3, uv.x, uv.y, uv.z, uv.w, bf0, bf1, sfu, sfb);
        au0 += p0; au1 += p1; au2 += p2; au3 += p3;
        Agp += 2304; Aup += 2304; Asf_g += 2304; Asf_u += 2304; Bp += 160;
    }
    red[(w * 2 + 0) * 128 + lane * 4 + 0] = ag0;
    red[(w * 2 + 0) * 128 + lane * 4 + 1] = ag1;
    red[(w * 2 + 0) * 128 + lane * 4 + 2] = ag2;
    red[(w * 2 + 0) * 128 + lane * 4 + 3] = ag3;
    red[(w * 2 + 1) * 128 + lane * 4 + 0] = au0;
    red[(w * 2 + 1) * 128 + lane * 4 + 1] = au1;
    red[(w * 2 + 1) * 128 + lane * 4 + 2] = au2;
    red[(w * 2 + 1) * 128 + lane * 4 + 3] = au3;
    __syncthreads();
    if (tid < 128) {
        int idx = tid;
        int ln = idx >> 2;
        int jj = idx & 3;
        int row = (ln >> 2) + ((jj >> 1) << 3);
        int col = ((ln & 3) << 1) + (jj & 1);
        float gsum = (red[0 * 128 + idx] + red[2 * 128 + idx]) +
                     (red[4 * 128 + idx] + red[6 * 128 + idx]);
        float usum = (red[1 * 128 + idx] + red[3 * 128 + idx]) +
                     (red[5 * 128 + idx] + red[7 * 128 + idx]);
        float d = 1.0f + expf(-gsum);
        float sv = (d == INFINITY) ? 0.0f : gsum / d;
        int r = rbase + row;
        int tok = tb + col;
        if (r < N && tok < T)
            Hb[(size_t)tok * (size_t)N + (size_t)r] = sv * usum;
    }
}

/* Same as nvfp4_gemm_omma but selects one of up to three weight matrices by
 * row-group block index.  Each branch dereferences a kernel parameter buffer
 * directly (no runtime pointer select), so the K loop stays branch-free. */
#define NV4_OMMA3_BODY(WP, YP, NP, RG) do { \
    int nb = K >> 6; \
    size_t rb = (size_t)nb * 40; \
    int tid = (int)threadIdx.x; \
    int w = tid >> 5; \
    int lane = tid & 31; \
    int gg = lane >> 2; \
    int tt = lane & 3; \
    int rbase = (RG) * 16; \
    int rowg = rbase + gg; \
    int rowh = rbase + gg + 8; \
    int tb = (int)blockIdx.y * 8; \
    int kb0 = tt >> 1; \
    int woff = (tt & 1) * 4; \
    int o0 = 4 + kb0 * 8 + woff; \
    int tokr = tb + gg; \
    int tokc = (tokr < T) ? tokr : 0; \
    const uint8_t *Ab = WP + (size_t)(RG) * (size_t)nb * 576u + \
                        (size_t)w * 576u; \
    const uint8_t *Ap = Ab + (size_t)lane * 16; \
    const uint8_t *Asf = Ab + 512 + (size_t)(gg + ((tt & 1) << 3)) * 4; \
    const uint8_t *Bbase = Xq + (size_t)tokc * rb + (size_t)w * 40; \
    const uint8_t *Bp = Bbase + (tt ? (size_t)(8 + tt * 8) : 0u); \
    int iters = nb >> 3; \
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f; \
    for (int it = 0; it < iters; it++) { \
        uint4 av = *(const uint4 *)(Ap); \
        uint32_t sfa = *(const uint32_t *)(Asf); \
        uint2 bv = *(const uint2 *)(Bp); \
        uint32_t bf0 = bv.x, bf1 = bv.y; \
        uint32_t sfb = *(const uint32_t *)(Bp + 8); \
        sfa &= 0x7f7f7f7fu; \
        sfb &= 0x7f7f7f7fu; \
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f; \
        NV4_OMMA(q0, q1, q2, q3, av.x, av.y, av.z, av.w, bf0, bf1, sfa, sfb); \
        acc0 += q0; acc1 += q1; acc2 += q2; acc3 += q3; \
        Ap += 4608; Asf += 4608; Bp += 320; \
    } \
    red[w * 128 + lane * 4 + 0] = acc0; \
    red[w * 128 + lane * 4 + 1] = acc1; \
    red[w * 128 + lane * 4 + 2] = acc2; \
    red[w * 128 + lane * 4 + 3] = acc3; \
    __syncthreads(); \
    if (tid < 128) { \
        int idx = tid; \
        int ln = idx >> 2; \
        int jj = idx & 3; \
        int row = (ln >> 2) + ((jj >> 1) << 3); \
        int col = ((ln & 3) << 1) + (jj & 1); \
        float v0 = (red[0 * 128 + idx] + red[1 * 128 + idx]) + \
                   (red[2 * 128 + idx] + red[3 * 128 + idx]); \
        float v1 = (red[4 * 128 + idx] + red[5 * 128 + idx]) + \
                   (red[6 * 128 + idx] + red[7 * 128 + idx]); \
        int tok = tb + col; \
        int r = rbase + row; \
        if (r < (NP) && tok < T) \
            (YP)[(size_t)tok * (size_t)(NP) + (size_t)r] = v0 + v1; \
    } \
} while (0)

__global__ void nvfp4_gemm_omma3(const uint8_t *W0, float *Y0, int N0,
                                 const uint8_t *W1, float *Y1, int N1,
                                 const uint8_t *W2, float *Y2, int N2,
                                 const uint8_t *Xq, int K, int T)
{
    if (K <= 0 || (K & 511) != 0) return;
    int G0 = N0 >> 4, G1 = N1 >> 4;
    int rg = (int)blockIdx.x;
    __shared__ float red[8 * 128];
    if (rg < G0) {
        NV4_OMMA3_BODY(W0, Y0, N0, rg);
    } else if (rg < G0 + G1) {
        NV4_OMMA3_BODY(W1, Y1, N1, rg - G0);
    } else {
        NV4_OMMA3_BODY(W2, Y2, N2, rg - G0 - G1);
    }
}

/* Fused residual add + RMS norm + NVFP4 quantization of the normalized row.
 * One block (256 threads) per row; four consecutive threads own one 16-float
 * sub-block, pair nibbles via shfl_down 2 and assemble the 4 scale bytes with
 * shfl_down 4/8/12 from the lane that mirrors the 64-weight block start. */
__global__ void nvfp4_add_rmsnorm_quant(const float *a, const float *b,
                                        float *dst, const float *gamma,
                                        float *y, uint32_t *Q,
                                        int cols, float eps)
{
    __shared__ float red[8];
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nb = cols >> 6;
    const float4 *a4 = (const float4 *)(a + (size_t)row * (size_t)cols);
    const float4 *b4 = (const float4 *)(b + (size_t)row * (size_t)cols);
    float4 *d4 = (float4 *)(dst + (size_t)row * (size_t)cols);
    const float4 *g4 = (const float4 *)gamma;
    float4 *y4 = (float4 *)(y + (size_t)row * (size_t)cols);
    uint32_t *Qrow = Q + (size_t)row * (size_t)nb * 10;
    int nvec = cols >> 2;
    float ss = 0.0f;
    for (int j = tid; j < nvec; j += 256) {
        float4 u = a4[j], v = b4[j];
        float4 w = make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w);
        d4[j] = w;
        ss += (w.x * w.x + w.y * w.y) + (w.z * w.z + w.w * w.w);
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float tot = red[0] + red[1] + red[2] + red[3] +
                red[4] + red[5] + red[6] + red[7];
    float inv = rsqrtf(tot / (float)cols + eps);
    for (int j = tid; j < nvec; j += 256) {
        float4 s = d4[j];
        float4 g = g4[j];
        float4 yn = make_float4(s.x * inv * g.x, s.y * inv * g.y,
                                s.z * inv * g.z, s.w * inv * g.w);
        y4[j] = yn;
        float amax = fmaxf(fmaxf(fabsf(yn.x), fabsf(yn.y)),
                           fmaxf(fabsf(yn.z), fabsf(yn.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        uint32_t sb = nvfp4_ue4m3_enc(amax * (1.0f / 6.0f));
        float sv = nvfp4_ue4m3_dec(sb);
        float qinv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
        uint32_t c0 = nvfp4_e2m1_enc(yn.x * qinv);
        uint32_t c1 = nvfp4_e2m1_enc(yn.y * qinv);
        uint32_t c2 = nvfp4_e2m1_enc(yn.z * qinv);
        uint32_t c3 = nvfp4_e2m1_enc(yn.w * qinv);
        uint32_t d0 = __shfl_down_sync(0xffffffffu, c0, 2);
        uint32_t d1 = __shfl_down_sync(0xffffffffu, c1, 2);
        uint32_t d2 = __shfl_down_sync(0xffffffffu, c2, 2);
        uint32_t d3 = __shfl_down_sync(0xffffffffu, c3, 2);
        uint32_t m = (uint32_t)tid & 3u;
        uint32_t kb = ((uint32_t)j >> 2) & 3u;
        uint32_t blk = (uint32_t)j >> 4;
        if (m < 2u) {
            uint32_t bb0 = c0 | (d0 << 4);
            uint32_t bb1 = c1 | (d1 << 4);
            uint32_t bb2 = c2 | (d2 << 4);
            uint32_t bb3 = c3 | (d3 << 4);
            uint32_t w = (bb0 & 255u) | ((bb1 & 255u) << 8) |
                         ((bb2 & 255u) << 16) | ((bb3 & 255u) << 24);
            uint32_t di = (kb & 1u) * 6u + (kb >> 1);
            uint32_t wsq = (m == 0u) ? 0u : ((kb & 1u) ? 2u : 4u);
            Qrow[(size_t)blk * 10 + di + wsq] = w;
        }
        uint32_t s1 = __shfl_down_sync(0xffffffffu, sb, 4);
        uint32_t s2 = __shfl_down_sync(0xffffffffu, sb, 8);
        uint32_t s3 = __shfl_down_sync(0xffffffffu, sb, 12);
        if (m == 0u && kb == 0u) {
            uint32_t sw = (sb & 127u) | ((s1 & 127u) << 8) |
                          ((s2 & 127u) << 16) | ((s3 & 127u) << 24);
            Qrow[(size_t)blk * 10 + 2] = sw;
        }
    }
}

/* Fused SwiGLU + NVFP4 quantization of the result for the down projection. */
__global__ void nvfp4_silu_mul_quant(const float *g, const float *u,
                                     float *out, uint32_t *Q,
                                     int cols)
{
    __shared__ float dummy_s[1];
    (void)dummy_s;
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int nb = cols >> 6;
    const float4 *g4 = (const float4 *)(g + (size_t)row * (size_t)cols);
    const float4 *u4 = (const float4 *)(u + (size_t)row * (size_t)cols);
    float4 *o4 = (float4 *)(out + (size_t)row * (size_t)cols);
    uint32_t *Qrow = Q + (size_t)row * (size_t)nb * 10;
    int nvec = cols >> 2;
    for (int j = tid; j < nvec; j += 256) {
        float4 gv = g4[j], uv = u4[j];
        float d0 = 1.0f + expf(-gv.x);
        float d1 = 1.0f + expf(-gv.y);
        float d2 = 1.0f + expf(-gv.z);
        float d3 = 1.0f + expf(-gv.w);
        float4 yn = make_float4(
            (d0 == INFINITY ? 0.0f : gv.x / d0) * uv.x,
            (d1 == INFINITY ? 0.0f : gv.y / d1) * uv.y,
            (d2 == INFINITY ? 0.0f : gv.z / d2) * uv.z,
            (d3 == INFINITY ? 0.0f : gv.w / d3) * uv.w);
        o4[j] = yn;
        float amax = fmaxf(fmaxf(fabsf(yn.x), fabsf(yn.y)),
                           fmaxf(fabsf(yn.z), fabsf(yn.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        uint32_t sb = nvfp4_ue4m3_enc(amax * (1.0f / 6.0f));
        float sv = nvfp4_ue4m3_dec(sb);
        float qinv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
        uint32_t c0 = nvfp4_e2m1_enc(yn.x * qinv);
        uint32_t c1 = nvfp4_e2m1_enc(yn.y * qinv);
        uint32_t c2 = nvfp4_e2m1_enc(yn.z * qinv);
        uint32_t c3 = nvfp4_e2m1_enc(yn.w * qinv);
        uint32_t d0c = __shfl_down_sync(0xffffffffu, c0, 2);
        uint32_t d1c = __shfl_down_sync(0xffffffffu, c1, 2);
        uint32_t d2c = __shfl_down_sync(0xffffffffu, c2, 2);
        uint32_t d3c = __shfl_down_sync(0xffffffffu, c3, 2);
        uint32_t m = (uint32_t)tid & 3u;
        uint32_t kb = ((uint32_t)j >> 2) & 3u;
        uint32_t blk = (uint32_t)j >> 4;
        if (m < 2u) {
            uint32_t bb0 = c0 | (d0c << 4);
            uint32_t bb1 = c1 | (d1c << 4);
            uint32_t bb2 = c2 | (d2c << 4);
            uint32_t bb3 = c3 | (d3c << 4);
            uint32_t w = (bb0 & 255u) | ((bb1 & 255u) << 8) |
                         ((bb2 & 255u) << 16) | ((bb3 & 255u) << 24);
            uint32_t di = (kb & 1u) * 6u + (kb >> 1);
            uint32_t wsq = (m == 0u) ? 0u : ((kb & 1u) ? 2u : 4u);
            Qrow[(size_t)blk * 10 + di + wsq] = w;
        }
        uint32_t s1 = __shfl_down_sync(0xffffffffu, sb, 4);
        uint32_t s2 = __shfl_down_sync(0xffffffffu, sb, 8);
        uint32_t s3 = __shfl_down_sync(0xffffffffu, sb, 12);
        if (m == 0u && kb == 0u) {
            uint32_t sw = (sb & 127u) | ((s1 & 127u) << 8) |
                          ((s2 & 127u) << 16) | ((s3 & 127u) << 24);
            Qrow[(size_t)blk * 10 + 2] = sw;
        }
    }
}


/* Causal GQA prefill attention (hd=64, heads=kvh*4) with fused NVFP4
 * quantization of the output rows for the o-projection. */
__global__ void nvfp4_prefill_attn_q(const float *q, const float *kt,
                                     const float *vt, float *kc, float *vc,
                                     float *out, uint32_t *Q,
                                     const float *ropecs, int T, int pos0,
                                     int heads, int kvh, int hd, float scale)
{
    (void)hd;
    const int g = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    if (g >= kvh || t >= T) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = g * 4 + warp;
    if (h >= heads) return;
    const int qd = heads * 64;
    const int kvd = kvh * 64;
    const float *cs_cur = ropecs + (size_t)(pos0 + t) * 64;
    if (tid < 32) {
        int j = tid;
        float c = cs_cur[j], sn = cs_cur[32 + j];
        const float *kp = kt + (size_t)t * (size_t)kvd + (size_t)g * 64 + 2 * j;
        float x0 = kp[0], x1 = kp[1];
        float *kcp = kc + (size_t)(pos0 + t) * (size_t)kvd +
                     (size_t)g * 64 + 2 * j;
        kcp[0] = x0 * c - x1 * sn;
        kcp[1] = x1 * c + x0 * sn;
    }
    if (tid < 64) {
        vc[(size_t)(pos0 + t) * (size_t)kvd + (size_t)g * 64 + tid] =
            vt[(size_t)t * (size_t)kvd + (size_t)g * 64 + tid];
    }
    const float *qp = q + (size_t)t * (size_t)qd + (size_t)h * 64;
    float qx0 = qp[2 * lane], qx1 = qp[2 * lane + 1];
    float cq = cs_cur[lane], sq = cs_cur[32 + lane];
    float qe = qx0 * cq - qx1 * sq;
    float qo = qx1 * cq + qx0 * sq;
    float o0 = 0.0f, o1 = 0.0f;
    float m = -1e30f, l = 0.0f;
    const int seq = pos0 + t + 1;
    for (int p = 0; p < seq; p++) {
        float ke, ko;
        if (p >= pos0) {
            const float *kp = kt + (size_t)(p - pos0) * (size_t)kvd +
                              (size_t)g * 64 + 2 * lane;
            const float *csp = ropecs + (size_t)p * 64;
            float x0 = kp[0], x1 = kp[1];
            float c = csp[lane], sn = csp[32 + lane];
            ke = x0 * c - x1 * sn;
            ko = x1 * c + x0 * sn;
        } else {
            const float *kp = kc + (size_t)p * (size_t)kvd +
                              (size_t)g * 64 + 2 * lane;
            ke = kp[0];
            ko = kp[1];
        }
        float dot = qe * ke + qo * ko;
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        dot *= scale;
        float nm = m > dot ? m : dot;
        float aa = expf(m - nm);
        float bb = expf(dot - nm);
        l = l * aa + bb;
        const float *vp = (p >= pos0)
            ? (vt + (size_t)(p - pos0) * (size_t)kvd + (size_t)g * 64)
            : (vc + (size_t)p * (size_t)kvd + (size_t)g * 64);
        o0 = o0 * aa + bb * vp[lane];
        o1 = o1 * aa + bb * vp[lane + 32];
        m = nm;
    }
    float inv = 1.0f / l;
    float ov0 = o0 * inv;
    float ov1 = o1 * inv;
    float *op = out + (size_t)t * (size_t)qd + (size_t)h * 64;
    op[lane] = ov0;
    op[lane + 32] = ov1;
    float am0 = fabsf(ov0), am1 = fabsf(ov1);
    am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 8));
    am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 4));
    am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
    am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 8));
    am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 4));
    am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
    am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
    uint32_t sb0 = nvfp4_ue4m3_enc(am0 * (1.0f / 6.0f));
    uint32_t sb1 = nvfp4_ue4m3_enc(am1 * (1.0f / 6.0f));
    float sv0 = nvfp4_ue4m3_dec(sb0);
    float sv1 = nvfp4_ue4m3_dec(sb1);
    float qi0 = (sv0 > 0.0f) ? (1.0f / sv0) : 0.0f;
    float qi1 = (sv1 > 0.0f) ? (1.0f / sv1) : 0.0f;
    uint32_t c0 = nvfp4_e2m1_enc(ov0 * qi0);
    uint32_t c1 = nvfp4_e2m1_enc(ov1 * qi1);
    uint32_t pa = __shfl_down_sync(0xffffffffu, c0, 8);
    uint32_t pb = __shfl_down_sync(0xffffffffu, c1, 8);
    uint32_t ba = c0 | (pa << 4);
    uint32_t bb = c1 | (pb << 4);
    uint32_t a1 = __shfl_down_sync(0xffffffffu, ba, 1);
    uint32_t a2 = __shfl_down_sync(0xffffffffu, ba, 2);
    uint32_t a3 = __shfl_down_sync(0xffffffffu, ba, 3);
    uint32_t b1 = __shfl_down_sync(0xffffffffu, bb, 1);
    uint32_t b2 = __shfl_down_sync(0xffffffffu, bb, 2);
    uint32_t b3 = __shfl_down_sync(0xffffffffu, bb, 3);
    uint32_t wa = (ba & 255u) | ((a1 & 255u) << 8) |
                  ((a2 & 255u) << 16) | ((a3 & 255u) << 24);
    uint32_t wb = (bb & 255u) | ((b1 & 255u) << 8) |
                  ((b2 & 255u) << 16) | ((b3 & 255u) << 24);
    uint32_t *Qrow = Q + ((size_t)t * (size_t)heads + (size_t)h) * 10;
    int half = lane >> 4;
    int l16 = lane & 15;
    if (l16 == 0) {
        Qrow[half * 6] = wa;
        Qrow[half * 6 + 1] = wb;
    }
    if (l16 == 4) {
        int base = 4 + half * 4;
        Qrow[base] = wa;
        Qrow[base + 1] = wb;
    }
    uint32_t n0 = __shfl_down_sync(0xffffffffu, sb0, 16);
    uint32_t n1 = __shfl_down_sync(0xffffffffu, sb1, 16);
    if (lane == 0) {
        Qrow[2] = (sb0 & 127u) | ((n0 & 127u) << 8) |
                  ((sb1 & 127u) << 16) | ((n1 & 127u) << 24);
    }
}


/* Repack one NVFP4 matrix into 16-row OMMA fragment blocks:
 *   per (16-row group, 64-K block) 576 B:
 *     [lane 0..31: a0,a1,a2,a3 at lane*16], [row 0..15 scale word at 512+4r].
 * Same total size as the GGUF row-major layout. */
__global__ void nvfp4_repack_omma(const uint8_t *W, uint32_t *P, int N, int K,
                                  int S)
{
    if (K <= 0 || (K & 63) != 0 || (N & 15) != 0 || S <= 0) return;
    int nb = K >> 6;
    int warp = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int rg = (int)blockIdx.x * 4 + warp;
    int b = (int)blockIdx.y;
    if (rg >= (N >> 4)) return;
    size_t rb = (size_t)nb * 36;
    int g = lane >> 2, t = lane & 3;
    int rowg = rg * 16 + g, rowh = rg * 16 + g + 8;
    int kb0 = t >> 1, woff = (t & 1) * 4;
    const uint8_t *Sg = W + (size_t)rowg * rb + (size_t)b * 36;
    const uint8_t *Sh = W + (size_t)rowh * rb + (size_t)b * 36;
    uint32_t a0 = *(const uint32_t *)(Sg + 4 + kb0 * 8 + woff);
    uint32_t a1 = *(const uint32_t *)(Sh + 4 + kb0 * 8 + woff);
    uint32_t a2 = *(const uint32_t *)(Sg + 4 + (kb0 + 2) * 8 + woff);
    uint32_t a3 = *(const uint32_t *)(Sh + 4 + (kb0 + 2) * 8 + woff);
    uint32_t *dst = P + ((size_t)rg * (size_t)nb + (size_t)b) * 144u;
    uint32_t *dp = dst + lane * 4;
    dp[0] = a0; dp[1] = a1; dp[2] = a2; dp[3] = a3;
    if (lane < 16) {
        int r = rg * 16 + lane;
        dst[128 + lane] =
            *(const uint32_t *)(W + (size_t)r * rb + (size_t)b * 36);
    }
}


#undef NV4_OMMA

#undef NV4DOT

#endif

#ifdef __cplusplus
}
#endif
