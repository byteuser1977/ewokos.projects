/*
 * q4k_gemv.cu - y = W * x with W in ggml Q4_K blocks, row-major [N, K].
 * K must be a multiple of 256.  Super-blocks (144 B = 256 weights) are
 * dequantized on the fly into the dot product, no per-thread scratch.
 *
 * GPU: the 4-bit integer tensor-core op (IMMA.16864.u4.s4).  A warp owns 16
 * rows and the raw quant words ARE the A operand, so a weight costs no
 * conversion at all (logic and shift ops issue at a quarter of the FMA rate
 * on GA10B and were the whole cost of a float formulation).  x is quantized
 * per super-block to 32-bit fixed point (exact to 2^-31 of the largest
 * element) and split into 8 balanced radix-16 digits, one per B column; the
 * low-nibble weights of a 32-byte quant pair sit in the even nibbles and the
 * high-nibble ones in the odd nibbles, so masking A picks the sub-block.
 * The 16 x 8 products come back as integers and are scaled per sub-block in
 * integer arithmetic; only the row total is converted to float.  The digit
 * table depends on x only: every block of threads builds it once per
 * segment of super-blocks into shared memory (a larger table costs L1 cache).
 *
 * Any 1D launch works (grid-stride over 16-row groups, one warp each);
 * about 16 blocks of 256 threads saturate the memory bus.  The sim twin is
 * the scalar float reference on lane 0 of each warp (one warp per row).
 * Single source: nvcc -arch=sm_87 -cubin (GPU) or cc -x c -DKUDA_SIM (sim).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include "quant.h"
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(KUDACC_PORTABLE) && !defined(KUDACC_RV)
/* one 16-byte quad = 4 words = 16 low-nibble weights (x0) + 16 high-nibble
 * weights (x1).  The 16-step loop is past the compiler's unroll cap, so it
 * stays rolled with one word live at a time (unrolled word-dot bodies spill
 * to TMU scratch on V3D). */
__device__ static inline float q4k_quad_dot(uint32_t w0, uint32_t w1,
                                            uint32_t w2, uint32_t w3,
                                            float ds0, float dm0,
                                            float ds1, float dm1,
                                            const float *x0, const float *x1)
{
    /* Affine factoring: ds0/dm0/ds1/dm1 are constant across the quad, so
     * accumulate the raw nibble-dot and the x-sum separately and apply the
     * scale/min once at the end:
     *   sum (ds*q - dm)*x  ==  ds*sum(q*x) - dm*sum(x).
     * Per weight pair this drops the two scale multiplies and two min
     * subtracts of the expanded form, leaving one mul (q*x) plus cheap adds
     * -- the ALU lever on compute-bound V3D dequant.  The loop stays rolled
     * with one word live at a time (unrolled bodies spill to TMU scratch). */
    float dot0 = 0.0f, dot1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
    for (int k = 0; k < 16; k++) {
        uint32_t v = k < 4 ? w0 : k < 8 ? w1 : k < 12 ? w2 : w3;
        uint32_t qb8 = (v >> (8 * (k & 3))) & 0xffu;
        float x0k = x0[k], x1k = x1[k];
        dot0 += (float)(qb8 & 0xFu) * x0k;
        dot1 += (float)(qb8 >> 4) * x1k;
        sx0 += x0k;
        sx1 += x1k;
    }
    return ds0 * dot0 - dm0 * sx0 + ds1 * dot1 - dm1 * sx1;
}

/* Word/vector-load twin of the byte-wise dequant-dot below: the 144-byte
 * super-block is 4-byte aligned whenever the row base is (144 = 4*36), so
 * the header loads as one uint4 and the 128 quant bytes as eight uint4.
 * On SSBO byte buffers kudacc lowers those to whole-word loads (36 per
 * block instead of ~150 byte extracts), the throughput lever on TMU-bound
 * targets like V3D 7.1.  One runtime-bound loop walks every 16-byte quad
 * of the row so it stays rolled: only one uint4 is live at a time.  Math
 * is identical: quad byte k is quant byte 16g+k, its low nibble feeds
 * x[16g+k], its high nibble x[16g+k+32]. */
__device__ static inline float q4k_row_dot_w(const uint8_t *row, const float *x,
                                             int nb)
{
    float acc = 0.0f;
    float d = 0.0f, dmin = 0.0f;
    uint32_t sy = 0, sz = 0, sw = 0;
    for (int g = 0; g < nb * 8; g++) {
        int b = g >> 3, q = g & 7;
        const uint8_t *blk = row + (size_t)b * 144;
        if (q == 0) {
            uint4 h = *(const uint4 *)blk;
            d = qk_h2f((uint16_t)(h.x & 0xffffu));
            dmin = qk_h2f((uint16_t)(h.x >> 16));
            sy = h.y; sz = h.z; sw = h.w;
        }
        int p = q >> 1;                 /* 32-byte pair of sub-blocks */
        float s0, m0, s1, m1;
        qk_scale_min_w(sy, sz, sw, 2 * p, &s0, &m0);
        qk_scale_min_w(sy, sz, sw, 2 * p + 1, &s1, &m1);
        float ds0 = d * s0, dm0 = dmin * m0;
        float ds1 = d * s1, dm1 = dmin * m1;
        uint4 qv = *(const uint4 *)(blk + 16 + q * 16);
        /* chunk p = q>>1 owns x[p*64 .. p*64+64): its low nibbles fill the
         * first 32 slots, high nibbles the second; quad q is half a chunk */
        const float *x0 = x + (size_t)b * 256 + (q >> 1) * 64 + (q & 1) * 16;
        const float *x1 = x0 + 32;
        acc += q4k_quad_dot(qv.x, qv.y, qv.z, qv.w,
                            ds0, dm0, ds1, dm1, x0, x1);
    }
    return acc;
}

/* Split-K range twin of q4k_row_dot_w: super-blocks [b0, b1) only, same
 * per-quad FP order.  Chunk partials are reduced serially in chunk order
 * by gemv_sk_red, so the grouped association is ids-verified rather than
 * bit-identical to the single-thread row dot. */
__device__ static inline float q4k_row_dot_w_range(const uint8_t *row,
                                                   const float *x,
                                                   int b0, int b1)
{
    float acc = 0.0f;
    float d = 0.0f, dmin = 0.0f;
    uint32_t sy = 0, sz = 0, sw = 0;
    for (int g = b0 * 8; g < b1 * 8; g++) {
        int b = g >> 3, q = g & 7;
        const uint8_t *blk = row + (size_t)b * 144;
        if (q == 0) {
            uint4 h = *(const uint4 *)blk;
            d = qk_h2f((uint16_t)(h.x & 0xffffu));
            dmin = qk_h2f((uint16_t)(h.x >> 16));
            sy = h.y; sz = h.z; sw = h.w;
        }
        int p = q >> 1;
        float s0, m0, s1, m1;
        qk_scale_min_w(sy, sz, sw, 2 * p, &s0, &m0);
        qk_scale_min_w(sy, sz, sw, 2 * p + 1, &s1, &m1);
        float ds0 = d * s0, dm0 = dmin * m0;
        float ds1 = d * s1, dm1 = dmin * m1;
        uint4 qv = *(const uint4 *)(blk + 16 + q * 16);
        const float *x0 = x + (size_t)b * 256 + (q >> 1) * 64 + (q & 1) * 16;
        const float *x1 = x0 + 32;
        acc += q4k_quad_dot(qv.x, qv.y, qv.z, qv.w,
                            ds0, dm0, ds1, dm1, x0, x1);
    }
    return acc;
}

/* Split-K GEMV for no-shuffle subsets: one thread per (row, K-chunk) so a
 * decode-sized N still fills the machine with independent load streams
 * (the one-thread-per-row body is latency-bound at ~1 GB/s).  part[i] with
 * i = row*S + c holds the chunk dot; gemv_sk_red sums the S partials. */
// v3d_grid_stride
__global__ void q4k_gemv_sk(const uint8_t *W, const float *x, float *part,
                            int N, int K, int S)
{
    int nb = K / 256, bc = nb / S;
    int n = N * S;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        int row = i / S, c = i - row * S;
        int b0 = c * bc, b1 = c == S - 1 ? nb : b0 + bc;
        part[i] = q4k_row_dot_w_range(W + (size_t)row * nb * 144, x, b0, b1);
    }
}

// v3d_grid_stride
__global__ void gemv_sk_red(const float *part, float *y, int N, int S)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x) {
        const float *p = part + (size_t)i * S;
        float acc = 0.0f;
        for (int c = 0; c < S; c++)
            acc += p[c];
        y[i] = acc;
    }
}
#endif

__device__ static inline float q4k_row_dot(const uint8_t *row, const float *x,
                                           int nb)
{
#ifdef KUDACC_PORTABLE
#ifndef KUDACC_RV
    /* alignment probe: kudacc emits the real low byte-offset bits for &1/&2
     * over SSBO pointers; unaligned rows keep the byte-wise path */
    if ((((uintptr_t)row & 1u) | ((uintptr_t)row & 2u)) == 0u)
        return q4k_row_dot_w(row, x, nb);
#endif
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 144;
        float d = qk_h2f(qk_rd16(blk));
        float dmin = qk_h2f(qk_rd16(blk + 2));
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        const float *xb = x + (size_t)b * 256;
        for (int p = 0; p < 4; p++) {
            float s0, m0, s1, m1;
            qk_scale_min(sc, 2 * p, &s0, &m0);
            qk_scale_min(sc, 2 * p + 1, &s1, &m1);
            float ds0 = d * s0, dm0 = dmin * m0;
            float ds1 = d * s1, dm1 = dmin * m1;
            const uint8_t *q = qs + p * 32;
            const float *x0 = xb + p * 64;
            const float *x1 = x0 + 32;
            for (int l = 0; l < 32; l++) {
                uint8_t ql = q[l];
                acc += (ds0 * (float)(ql & 0xFu) - dm0) * x0[l]
                     + (ds1 * (float)(ql >> 4)   - dm1) * x1[l];
            }
        }
    }
    return acc;
#else
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 144;
        float d = qk_h2f(qk_rd16(blk));
        float dmin = qk_h2f(qk_rd16(blk + 2));
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        const float *xb = x + b * 256;
        for (int j = 0; j < 8; j++) {
            float s, m;
            qk_scale_min(sc, j, &s, &m);
            float ds = d * s, mm = dmin * m;
            const uint8_t *q = qs + (j / 2) * 32;
            const float *xj = xb + j * 32;
            if (j & 1) {
                for (int l = 0; l < 32; l++)
                    acc += (ds * (float)(q[l] >> 4) - mm) * xj[l];
            } else {
                for (int l = 0; l < 32; l++)
                    acc += (ds * (float)(q[l] & 0xF) - mm) * xj[l];
            }
        }
    }
    return acc;
#endif
}

__device__ static inline float q4kr_row_dot(const uint8_t *W, const float *x,
                                            int row, int nb)
{
    int rg = row >> 4, gr = row & 15, half = gr >> 3;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *G = W + ((size_t)rg * nb + b) * 2304;
        const uint8_t *blk = G + gr * 16;
        float d = qk_h2f(qk_rd16(blk));
        float dmin = qk_h2f(qk_rd16(blk + 2));
        const uint8_t *sc = blk + 4;
        const float *xb = x + b * 256;
        for (int j = 0; j < 8; j++) {
            float s, m;
            qk_scale_min(sc, j, &s, &m);
            float ds = d * s, mm = dmin * m;
            for (int l = 0; l < 32; l++) {
                int lane = (gr & 7) * 4 + l / 8;
                const uint8_t *q = G + 256 + (j / 2) * 512 + half * 256 +
                                   lane * 8 + (l & 7);
                int v = (j & 1) ? (*q >> 4) : (*q & 0xF);
                acc += (ds * (float)v - mm) * xb[j * 32 + l];
            }
        }
    }
    return acc;
}

#ifndef KUDA_SIM
__device__ static inline void q4k_rope_rows(float *y, int N,
                                            const float *cs, int hd)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nw = (gridDim.x * blockDim.x) >> 5;
    for (int i = (tid >> 5) * 2; i < N; i += nw * 2) {
        int j = (i % hd) >> 1;
        float a = y[i], b = y[i + 1];
        float c = cs[2 * j], s = cs[2 * j + 1];
        y[i] = a * c - b * s;
        y[i + 1] = a * s + b * c;
    }
}
#endif

#ifdef KUDA_SIM
__global__ void q4k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N; i += nw)
        y[i] = q4k_row_dot(W + (size_t)i * nb * 144, x, nb);
}

__global__ void q4k_gemv3(const uint8_t *W0, float *y0, int N0,
                          const uint8_t *W1, float *y1, int N1,
                          const uint8_t *W2, float *y2, int N2,
                          const float *x, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N0; i += nw)
        y0[i] = q4k_row_dot(W0 + (size_t)i * nb * 144, x, nb);
    for (int i = warp; i < N1; i += nw)
        y1[i] = q4k_row_dot(W1 + (size_t)i * nb * 144, x, nb);
    for (int i = warp; i < N2; i += nw)
        y2[i] = q4k_row_dot(W2 + (size_t)i * nb * 144, x, nb);
}

__global__ void q4k_gemvr(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N; i += nw)
        y[i] = q4kr_row_dot(W, x, i, nb);
}

__global__ void q4k_gemv3r(const uint8_t *W0, float *y0, int N0,
                           const uint8_t *W1, float *y1, int N1,
                           const uint8_t *W2, float *y2, int N2,
                           const float *x, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N0; i += nw)
        y0[i] = q4kr_row_dot(W0, x, i, nb);
    for (int i = warp; i < N1; i += nw)
        y1[i] = q4kr_row_dot(W1, x, i, nb);
    for (int i = warp; i < N2; i += nw)
        y2[i] = q4kr_row_dot(W2, x, i, nb);
}

__global__ void q4k_gemv3r_rope(const uint8_t *W0, float *y0, int N0,
                                const uint8_t *W1, float *y1, int N1,
                                const uint8_t *W2, float *y2, int N2,
                                const float *x, int K,
                                const float *cs, int hd)
{
    int nb = K / 256;
    for (int i = 0; i < N0; i++)
        y0[i] = q4kr_row_dot(W0, x, i, nb);
    for (int i = 0; i < N1; i++)
        y1[i] = q4kr_row_dot(W1, x, i, nb);
    for (int i = 0; i < N2; i++)
        y2[i] = q4kr_row_dot(W2, x, i, nb);
    if (cs) {
        for (int m = 0; m < 2; m++) {
            float *y = m ? y1 : y0;
            int N = m ? N1 : N0;
            for (int i = 0; i < N; i += 2) {
                int j = i % hd;
                float a = y[i], b = y[i + 1];
                float c = cs[j], s = cs[j + 1];
                y[i] = a * c - b * s;
                y[i + 1] = a * s + b * c;
            }
        }
    }
}

/* T x-columns against one weight read; column c reads x + c*K and writes
 * y + c*N. */
__global__ void q4k_gemv2r(const uint8_t *W, const float *x, float *y,
                           int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int c = 0; c < 2; c++)
        for (int i = warp; i < N; i += nw)
            y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q4k_gemvc3r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int c = 0; c < 3; c++)
        for (int i = warp; i < N; i += nw)
            y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q4k_gemvc6r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int c = 0; c < 6; c++)
        for (int i = warp; i < N; i += nw)
            y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q4k_gemvc7r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int c = 0; c < 7; c++)
        for (int i = warp; i < N; i += nw)
            y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q4k_gemvc8r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int c = 0; c < 8; c++)
        for (int i = warp; i < N; i += nw)
            y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
}

/* int16-activation twin of the same float reference: the 2-tok/IMMA
 * quantization is a GPU-path detail, the sim contract stays the row dot. */
__global__ void q4k_gemvc8r2(const uint8_t *W, const float *x, float *y,
                             int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int c = 0; c < 8; c++)
        for (int i = warp; i < N; i += nw)
            y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
}

float q4kr_row_dot_sim(const uint8_t *W, const float *x, int row, int nb)
{
    return q4kr_row_dot(W, x, row, nb);
}
#else
}
#define T4_LIM 1996488704.0f         /* 0x77000000: |fixed point| bound */

#define T4_IMMA(c, a, b, z) asm volatile( \
    "mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};" \
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) \
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(z))

/* 6-bit scale of sub-block j (constant j) from the header words */
__device__ static inline int t4_scale(uint4 h, int j)
{
    if (j < 4)
        return (int)((h.y >> (8 * j)) & 63u);
    /* same folding as the mins: one word shared by all four high sub-blocks */
    uint32_t u = (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u);
    return (int)((u >> (8 * (j - 4))) & 63u);
}

/* The 6-bit mins use two layouts: sub-blocks 0..3 are the low 6 bits of each
 * h.z byte; 4..7 combine h.w's high nibble with h.z bits 6-7.  Folding both
 * into one word lets a caller pick the layout once (t is lane-invariant)
 * instead of computing both arms on every call. */
__device__ static inline uint32_t t4_msrc(uint4 h, int t)
{
    uint32_t u = ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u);
    return t < 2 ? h.z : u;
}
__device__ static inline float t4_minf(uint32_t src, int t, int c)
{
    return (float)((src >> (16 * (t & 1) + 8 * c)) & 63u);
}
/* 6-bit min of sub-block 2t+c of the lane (t = lane & 3, variable) */
__device__ static inline float t4_min(uint4 h, int t, int c)
{
    return t4_minf(t4_msrc(h, t), t, c);
}

#define T4_PAIR_B(p, operand) do { \
    uint2 w0 = packed ? *(const uint2 *)(B0 + 512 * (p)) : \
                        *(const uint2 *)(B0 + 16 + 32 * (p) + 8 * t); \
    uint2 w1 = packed ? *(const uint2 *)(B1 + 512 * (p)) : \
                        *(const uint2 *)(B1 + 16 + 32 * (p) + 8 * t); \
    uint2 bb = (operand); \
    uint32_t al[4] = { w0.x & 0x0f0f0f0fu, w1.x & 0x0f0f0f0fu, \
                       w0.y & 0x0f0f0f0fu, w1.y & 0x0f0f0f0fu }; \
    uint32_t ah[4] = { w0.x & 0xf0f0f0f0u, w1.x & 0xf0f0f0f0u, \
                       w0.y & 0xf0f0f0f0u, w1.y & 0xf0f0f0f0u }; \
    int c[4]; \
    T4_IMMA(c, al, bb, zero); \
    acc0 += t4_scale(h0, 2 * (p)) * (c[0] + 16 * c[1]); \
    acc1 += t4_scale(h1, 2 * (p)) * (c[2] + 16 * c[3]); \
    T4_IMMA(c, ah, bb, zero); \
    acc0 += t4_scale(h0, 2 * (p) + 1) * (c[0] + 16 * c[1]); \
    acc1 += t4_scale(h1, 2 * (p) + 1) * (c[2] + 16 * c[3]); \
} while (0)

#define T4_PAIR_STRIDE(p, stride) T4_PAIR_B(p, BT[(b * 4 + (p)) * (stride) + lane])
#define T4_PAIR(p) T4_PAIR_STRIDE(p, 32)

#define T4_PACK_WARP_STRIDE(src, slot, stride) do { \
    const float4 *ptr = (const float4 *)((src) + lane * 8); \
    float4 lo = ptr[0], hi = ptr[1]; \
    float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w}; \
    float m = 0.0f; \
    _Pragma("unroll") \
    for (int i = 0; i < 8; i++) m = fmaxf(m, fabsf(v[i])); \
    _Pragma("unroll") \
    for (int h = 16; h; h >>= 1) \
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, h)); \
    float qs = m > 0.0f ? T4_LIM / m : 0.0f; \
    float u0 = (lo.x + lo.y) + (lo.z + lo.w); \
    float u1 = (hi.x + hi.y) + (hi.z + hi.w); \
    /* Only lane 0 of each quartet writes the ordered float4 sum. */ \
    float sum = u0 + u1; \
    _Pragma("unroll") \
    for (int i = 1; i < 4; i++) { \
        sum += __shfl_xor_sync(0xffffffffu, u0, i); \
        sum += __shfl_xor_sync(0xffffffffu, u1, i); \
    } \
    if (t == 0) X[(slot) * 8 + g] = sum; \
    if (lane == 0) XS[(slot)] = m / T4_LIM; \
    /* Adjacent 32-value groups carry opposite nibbles of each digit. */ \
    int odd = g & 1; \
    uint32_t digits[8]; \
    _Pragma("unroll") \
    for (int i = 0; i < 8; i++) { \
        uint32_t a = ((uint32_t)__float2int_rn(v[i] * qs) + 0x88888888u) ^ 0x88888888u; \
        uint32_t d = __shfl_xor_sync(0xffffffffu, a, 4); \
        digits[i] = odd ? ((d >> 4) & 0x0f0f0f0fu) | (a & 0xf0f0f0f0u) : \
                          (a & 0x0f0f0f0fu) | ((d << 4) & 0xf0f0f0f0u); \
    } \
    _Pragma("unroll") \
    for (int n = 0; n < 4; n++) { \
        uint32_t sel = (uint32_t)n | ((uint32_t)(4 + n) << 4); \
        uint32_t b0 = __byte_perm(__byte_perm(digits[0], digits[1], sel), \
                                  __byte_perm(digits[2], digits[3], sel), 0x5410u); \
        uint32_t b1 = __byte_perm(__byte_perm(digits[4], digits[5], sel), \
                                  __byte_perm(digits[6], digits[7], sel), 0x5410u); \
        BT[((slot) * 4 + (lane >> 3)) * (stride) + n * 8 + (lane & 7)] = make_uint2(b0, b1); \
    } \
} while (0)

#define T4_PACK_WARP(src, slot) T4_PACK_WARP_STRIDE(src, slot, 32)

/* Up to three matrices against the same x in one launch (q/k/v, gate/up):
 * the digit tables are built once and the 16-row groups of the matrices are
 * simply concatenated.  Unused matrices have N = 0. */
template<int SEG, int DIRECTV>
__device__ __forceinline__ void t4_run(const uint8_t *W0, float *y0, int N0,
                                       const uint8_t *W1, float *y1, int N1,
                                       const uint8_t *W2, float *y2, int N2,
                                       const float *x, int K, int packed,
                                       const float *cs, int hd, unsigned *tsec)
{
    __shared__ uint2 BT[SEG * 4 * 32];
    __shared__ float X[SEG * 8];
    __shared__ float M[SEG * 8];
    __shared__ float QS[SEG];
    __shared__ float XS[SEG];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if ((((uintptr_t)W0 | (uintptr_t)W1 | (uintptr_t)W2 | (uintptr_t)x) & 15) != 0 ||
        (blockDim.x & 31) != 0) {
        if (lane != 0)
            return;
        for (int i = warp; i < N0; i += nw)
            y0[i] = packed ? q4kr_row_dot(W0, x, i, nb) :
                             q4k_row_dot(W0 + (size_t)i * nb * 144, x, nb);
        for (int i = warp; i < N1; i += nw)
            y1[i] = packed ? q4kr_row_dot(W1, x, i, nb) :
                             q4k_row_dot(W1 + (size_t)i * nb * 144, x, nb);
        for (int i = warp; i < N2; i += nw)
            y2[i] = packed ? q4kr_row_dot(W2, x, i, nb) :
                             q4k_row_dot(W2 + (size_t)i * nb * 144, x, nb);
        if (cs) {
            q4k_rope_rows(y0, N0, cs, hd);
            q4k_rope_rows(y1, N1, cs, hd);
        }
        return;
    }
    int G0 = (N0 + 15) / 16, G1 = (N1 + 15) / 16, G2 = (N2 + 15) / 16;
    int groups = G0 + G1 + G2;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) >= groups)
        return;
    float pw = t == 0 ? 1.0f : t == 1 ? 256.0f : t == 2 ? 65536.0f : 16777216.0f;
    int zero = 0;
    for (int rg = warp; rg < groups; rg += nw) {
        int N = N0, lg = rg;
        float *y = y0;
        if (lg >= G0) {
            lg -= G0; y = y1; N = N1;
            if (lg >= G1) {
                lg -= G1; y = y2; N = N2;
            }
        }
        int i0 = lg * 16 + g, i1 = i0 + 8;
        if (t == 0 && i0 < N) y[i0] = 0.0f;
        if (t == 0 && i1 < N) y[i1] = 0.0f;
    }
    __syncthreads();
    for (int sb0 = 0; sb0 < nb; sb0 += SEG) {
        int ns = nb - sb0 < SEG ? nb - sb0 : SEG;
        const float *xs0 = x + sb0 * 256;
        if (DIRECTV) {
            for (int b = threadIdx.x >> 5; b < ns; b += blockDim.x >> 5) {
                T4_PACK_WARP(xs0 + b * 256, b);
            }
        } else {
            for (int j = threadIdx.x; j < ns * 8; j += blockDim.x) {
                const float4 *p = (const float4 *)(xs0 + j * 32);
                float s = 0.0f, m = 0.0f;
                for (int i = 0; i < 8; i++) {
                    float4 v = p[i];
                    s += (v.x + v.y) + (v.z + v.w);
                    m = fmaxf(fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y))),
                              fmaxf(fabsf(v.z), fabsf(v.w)));
                }
                X[j] = s;
                M[j] = m;
            }
            __syncthreads();
            for (int b = threadIdx.x; b < ns; b += blockDim.x) {
                float m = 0.0f;
                for (int i = 0; i < 8; i++)
                    m = fmaxf(m, M[b * 8 + i]);
                QS[b] = m > 0.0f ? T4_LIM / m : 0.0f;
                XS[b] = m / T4_LIM;
            }
            __syncthreads();
            for (int e = threadIdx.x; e < ns * 16; e += blockDim.x) {
                int b = e >> 4, p = (e >> 2) & 3, tt = e & 3;
                float qs = QS[b];
                const float *xl = xs0 + b * 256 + (2 * p) * 32 + 8 * tt;
                const float *xh = xl + 32;
                /* byte k of ev[i] / od[i]: digits 2k / 2k+1 of the low-nibble
                 * weight's x (low nibble) and the high-nibble weight's x */
                uint32_t ev[8], od[8];
                for (int i = 0; i < 8; i++) {
                    uint32_t l = ((uint32_t)__float2int_rn(xl[i] * qs) + 0x88888888u) ^ 0x88888888u;
                    uint32_t h = ((uint32_t)__float2int_rn(xh[i] * qs) + 0x88888888u) ^ 0x88888888u;
                    ev[i] = (l & 0x0f0f0f0fu) | ((h << 4) & 0xf0f0f0f0u);
                    od[i] = ((l >> 4) & 0x0f0f0f0fu) | (h & 0xf0f0f0f0u);
                }
                for (int n = 0; n < 8; n++) {
                    const uint32_t *v = (n & 1) ? od : ev;
                    uint32_t sel = (uint32_t)(n >> 1) | ((uint32_t)(4 + (n >> 1)) << 4);
                    uint32_t b0 = __byte_perm(__byte_perm(v[0], v[1], sel),
                                              __byte_perm(v[2], v[3], sel), 0x5410u);
                    uint32_t b1 = __byte_perm(__byte_perm(v[4], v[5], sel),
                                              __byte_perm(v[6], v[7], sel), 0x5410u);
                    BT[(b * 4 + p) * 32 + n * 4 + tt] = make_uint2(b0, b1);
                }
            }
        }
        __syncthreads();
#ifdef KUDACC_TIMING
        if (blockIdx.x == 0 && threadIdx.x == 0) tsec[0] = clock();
#endif
        for (int rg = warp; rg < groups; rg += nw) {
            const uint8_t *W = W0;
            float *y = y0;
            int N = N0, lg = rg;
            if (lg >= G0) {
                lg -= G0; W = W1; y = y1; N = N1;
                if (lg >= G1) {
                    lg -= G1; W = W2; y = y2; N = N2;
                }
            }
            int i0 = lg * 16 + g, i1 = i0 + 8;
            int r0 = i0 < N ? i0 : N - 1, r1 = i1 < N ? i1 : N - 1;
            const float *rcs = rg < G0 + G1 ? cs : NULL;
            float ra0 = 0.0f, ra1 = 0.0f;
            for (int b = 0; b < ns; b++) {
                const uint8_t *B0, *B1;
                uint4 h0, h1;
                if (packed) {
                    const uint8_t *G = W + ((size_t)lg * nb + sb0 + b) * 2304;
                    h0 = *((const uint4 *)G + g);
                    h1 = *((const uint4 *)G + g + 8);
                    B0 = G + 256 + lane * 8;
                    B1 = B0 + 256;
                } else {
                    B0 = W + ((size_t)r0 * nb + sb0 + b) * 144;
                    B1 = W + ((size_t)r1 * nb + sb0 + b) * 144;
                    h0 = *(const uint4 *)B0;
                    h1 = *(const uint4 *)B1;
                }
                int acc0 = 0, acc1 = 0;
                T4_PAIR(0);
                T4_PAIR(1);
                T4_PAIR(2);
                T4_PAIR(3);
                float xa = X[b * 8 + 2 * t], xb = X[b * 8 + 2 * t + 1];
                uint32_t ms0 = t4_msrc(h0, t), ms1 = t4_msrc(h1, t);
                float mt0 = t4_minf(ms0, t, 0) * xa + t4_minf(ms0, t, 1) * xb;
                float mt1 = t4_minf(ms1, t, 0) * xa + t4_minf(ms1, t, 1) * xb;
                float sc = XS[b] * pw;
                ra0 += qk_h2f_hw(h0.x & 0xffffu) * (sc * (float)acc0) -
                       qk_h2f_hw(h0.x >> 16) * mt0;
                ra1 += qk_h2f_hw(h1.x & 0xffffu) * (sc * (float)acc1) -
                       qk_h2f_hw(h1.x >> 16) * mt1;
            }
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 1);
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 2);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 1);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 2);
            if (t == 0) {
                if (rcs && sb0 + ns == nb) {
                    float rb0 = __shfl_xor_sync(0x11111111u, ra0, 4);
                    float rb1 = __shfl_xor_sync(0x11111111u, ra1, 4);
                    if ((g & 1) == 0) {
                        if (i0 < N) {
                            float a = sb0 ? y[i0] + ra0 : ra0;
                            float b = sb0 ? y[i0 + 1] + rb0 : rb0;
                            int j = i0 % hd;
                            float c = rcs[j], s = rcs[j + 1];
                            y[i0] = a * c - b * s;
                            y[i0 + 1] = a * s + b * c;
                        }
                        if (i1 < N) {
                            float a = sb0 ? y[i1] + ra1 : ra1;
                            float b = sb0 ? y[i1 + 1] + rb1 : rb1;
                            int j = i1 % hd;
                            float c = rcs[j], s = rcs[j + 1];
                            y[i1] = a * c - b * s;
                            y[i1 + 1] = a * s + b * c;
                        }
                    }
                } else {
                    if (rg < G0) {
                        if (i0 < N0) y0[i0] += ra0;
                        if (i1 < N0) y0[i1] += ra1;
                    } else if (rg < G0 + G1) {
                        if (i0 < N1) y1[i0] += ra0;
                        if (i1 < N1) y1[i1] += ra1;
                    } else if (DIRECTV && ns == nb) {
                        if (i0 < N2) y2[i0] = ra0;
                        if (i1 < N2) y2[i1] = ra1;
                    } else {
                        if (i0 < N2) y2[i0] += ra0;
                        if (i1 < N2) y2[i1] += ra1;
                    }
                }
            }
        }
        __syncthreads();
    }
}

template<int SEG, int SINGLE>
__device__ __forceinline__ void t4_packed(const uint8_t *W0, float *y0, int N0,
                                          const uint8_t *W1, float *y1, int N1,
                                          const uint8_t *W2, float *y2, int N2,
                                          const float *x, int K)
{
    const int packed = 1;
    /* Shift adjacent rows by 16 banks to avoid paired STS.64 conflicts. */
    const int bt_stride = 32 + 8 * SINGLE;
    __shared__ uint2 BT[SEG * 4 * (32 + 8 * SINGLE)];
    __shared__ float X[SEG * 8];
    __shared__ float XS[SEG];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if ((((uintptr_t)W0 | (uintptr_t)W1 | (uintptr_t)W2 | (uintptr_t)x) & 15) != 0 ||
        (blockDim.x & 31) != 0) {
        int stride = gridDim.x * blockDim.x;
        for (int i = tid; i < N0; i += stride)
            y0[i] = q4kr_row_dot(W0, x, i, nb);
        for (int i = tid; i < N1; i += stride)
            y1[i] = q4kr_row_dot(W1, x, i, nb);
        for (int i = tid; i < N2; i += stride)
            y2[i] = q4kr_row_dot(W2, x, i, nb);
        return;
    }
    int G0 = (N0 + 15) / 16, G1 = (N1 + 15) / 16, G2 = (N2 + 15) / 16;
    int groups = G0 + G1 + G2;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) >= groups)
        return;
    float pw = t == 0 ? 1.0f : t == 1 ? 256.0f : t == 2 ? 65536.0f : 16777216.0f;
    int zero = 0;
    if (nb == 0) {
        for (int i = tid; i < N0; i += nw * 32) y0[i] = 0.0f;
        for (int i = tid; i < N1; i += nw * 32) y1[i] = 0.0f;
        for (int i = tid; i < N2; i += nw * 32) y2[i] = 0.0f;
        return;
    }
    for (int sb0 = 0; sb0 < nb; sb0 += SEG) {
        int ns = nb - sb0 < SEG ? nb - sb0 : SEG;
        const float *xs0 = x + sb0 * 256;
        for (int b = threadIdx.x >> 5; b < ns; b += blockDim.x >> 5) {
            T4_PACK_WARP_STRIDE(xs0 + b * 256, b, bt_stride);
        }
        __syncthreads();
        for (int rg = warp; rg < groups; rg += nw) {
            const uint8_t *W = W0;
            int lg = rg;
            if (!SINGLE) {
                if (lg >= G0) {
                    lg -= G0; W = W1;
                    if (lg >= G1) {
                        lg -= G1; W = W2;
                    }
                }
            }
            float ra0 = 0.0f, ra1 = 0.0f;
            for (int b = 0; b < ns; b++) {
                const uint8_t *G = W + ((size_t)lg * nb + sb0 + b) * 2304;
                const uint8_t *B0 = G + 256 + lane * 8;
                const uint8_t *B1 = B0 + 256;
                uint2 digit[2];
                /* Keep table indices separate from the post-MMA X/XS offsets. */
                if (SINGLE)
                    for (int p = 0; p < 2; p++)
                        digit[p] = BT[b * (4 * bt_stride) + p * bt_stride + lane];
                uint4 h0, h1;
                h0 = *((const uint4 *)G + g);
                h1 = *((const uint4 *)G + g + 8);
                int acc0 = 0, acc1 = 0;
                if (SINGLE) {
                    T4_PAIR_B(0, digit[0]);
                    T4_PAIR_B(1, digit[1]);
                    for (int p = 0; p < 2; p++)
                        digit[p] = BT[b * (4 * bt_stride) + (p + 2) * bt_stride + lane];
                    T4_PAIR_B(2, digit[0]);
                    T4_PAIR_B(3, digit[1]);
                } else {
                    T4_PAIR_STRIDE(0, bt_stride);
                    T4_PAIR_STRIDE(1, bt_stride);
                    T4_PAIR_STRIDE(2, bt_stride);
                    T4_PAIR_STRIDE(3, bt_stride);
                }
                float xa = X[b * 8 + 2 * t], xb = X[b * 8 + 2 * t + 1];
                uint32_t ms0 = t4_msrc(h0, t), ms1 = t4_msrc(h1, t);
                float mt0 = t4_minf(ms0, t, 0) * xa + t4_minf(ms0, t, 1) * xb;
                float mt1 = t4_minf(ms1, t, 0) * xa + t4_minf(ms1, t, 1) * xb;
                float sc = XS[b] * pw;
                ra0 += qk_h2f_hw(h0.x & 0xffffu) * (sc * (float)acc0) -
                       qk_h2f_hw(h0.x >> 16) * mt0;
                ra1 += qk_h2f_hw(h1.x & 0xffffu) * (sc * (float)acc1) -
                       qk_h2f_hw(h1.x >> 16) * mt1;
            }
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 1);
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 2);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 1);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 2);
            if (t == 0) {
                int i0 = lg * 16 + g, i1 = i0 + 8;
                if (SINGLE || rg < G0) {
                    if (i0 < N0) {
                        if (sb0 == 0) y0[i0] = 0.0f + ra0;
                        else y0[i0] += ra0;
                    }
                    if (i1 < N0) {
                        if (sb0 == 0) y0[i1] = 0.0f + ra1;
                        else y0[i1] += ra1;
                    }
                } else if (rg < G0 + G1) {
                    if (i0 < N1) {
                        if (sb0 == 0) y1[i0] = 0.0f + ra0;
                        else y1[i0] += ra0;
                    }
                    if (i1 < N1) {
                        if (sb0 == 0) y1[i1] = 0.0f + ra1;
                        else y1[i1] += ra1;
                    }
                } else {
                    if (i0 < N2) {
                        if (sb0 == 0) y2[i0] = ns == nb ? ra0 : 0.0f + ra0;
                        else y2[i0] += ra0;
                    }
                    if (i1 < N2) {
                        if (sb0 == 0) y2[i1] = ns == nb ? ra1 : 0.0f + ra1;
                        else y2[i1] += ra1;
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* T x-columns against one weight read (packed layout).  The A operands (raw
 * quant words) and the per-sub-block scales of a 16-row group are fetched once
 * and reused for every column; only the B operand (that column's radix-16
 * digit table) and the accumulators differ, so the weight traffic of a T-token
 * prefill batch is that of a single token. */
#define T4_PAIR_T(p) do { \
    int sl0 = t4_scale(h0, 2 * (p)), sl1 = t4_scale(h1, 2 * (p)); \
    int sh0 = t4_scale(h0, 2 * (p) + 1), sh1 = t4_scale(h1, 2 * (p) + 1); \
    _Pragma("unroll") \
    for (int q = 0; q < T; q++) { \
        uint2 w0 = *(const uint2 *)(B0 + 512 * (p)); \
        uint2 w1 = *(const uint2 *)(B1 + 512 * (p)); \
        uint32_t al[4] = { w0.x & 0x0f0f0f0fu, w1.x & 0x0f0f0f0fu, \
                           w0.y & 0x0f0f0f0fu, w1.y & 0x0f0f0f0fu }; \
        uint32_t ah[4] = { w0.x & 0xf0f0f0f0u, w1.x & 0xf0f0f0f0u, \
                           w0.y & 0xf0f0f0f0u, w1.y & 0xf0f0f0f0u }; \
        uint2 bb = BT[((q * SEG + b) * 4 + (p)) * 32 + lane]; \
        int c[4]; \
        T4_IMMA(c, al, bb, zero); \
        acc[q][0] += sl0 * (c[0] + 16 * c[1]); \
        acc[q][1] += sl1 * (c[2] + 16 * c[3]); \
        T4_IMMA(c, ah, bb, zero); \
        acc[q][0] += sh0 * (c[0] + 16 * c[1]); \
        acc[q][1] += sh1 * (c[2] + 16 * c[3]); \
    } \
} while (0)

template<int SEG, int T>
__device__ __forceinline__ void t4_runT(const uint8_t *W, float *y, int N,
                                        const float *x, int K)
{
    __shared__ uint2 BT[T * SEG * 4 * 32];
    __shared__ float X[T * SEG * 8];
    __shared__ float XS[T * SEG];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if ((((uintptr_t)W | (uintptr_t)x) & 15) != 0 || (blockDim.x & 31) != 0) {
        int stride = gridDim.x * blockDim.x;
        for (int c = 0; c < T; c++)
            for (int i = tid; i < N; i += stride)
                y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
        return;
    }
    int groups = (N + 15) / 16;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) >= groups)
        return;
    float pw = t == 0 ? 1.0f : t == 1 ? 256.0f : t == 2 ? 65536.0f : 16777216.0f;
    int zero = 0;
    for (int sb0 = 0; sb0 < nb; sb0 += SEG) {
        int ns = nb - sb0 < SEG ? nb - sb0 : SEG;
        for (int e = threadIdx.x >> 5; e < T * ns; e += blockDim.x >> 5) {
            int b = e / T, c = e - b * T;
            T4_PACK_WARP(x + (size_t)c * K + (sb0 + b) * 256, c * SEG + b);
        }
        __syncthreads();
        for (int lg = warp; lg < groups; lg += nw) {
            int i0 = lg * 16 + g, i1 = i0 + 8;
            float ra[T][2];
            for (int c = 0; c < T; c++)
                ra[c][0] = ra[c][1] = 0.0f;
            for (int b = 0; b < ns; b++) {
                const uint8_t *G = W + ((size_t)lg * nb + sb0 + b) * 2304;
                uint4 h0 = *((const uint4 *)G + g);
                uint4 h1 = *((const uint4 *)G + g + 8);
                const uint8_t *B0 = G + 256 + lane * 8;
                const uint8_t *B1 = B0 + 256;
                int acc[T][2];
                for (int c = 0; c < T; c++)
                    acc[c][0] = acc[c][1] = 0;
                T4_PAIR_T(0);
                T4_PAIR_T(1);
                T4_PAIR_T(2);
                T4_PAIR_T(3);
                float d0 = qk_h2f_hw(h0.x & 0xffffu);
                float dm0 = qk_h2f_hw(h0.x >> 16);
                float d1 = qk_h2f_hw(h1.x & 0xffffu);
                float dm1 = qk_h2f_hw(h1.x >> 16);
                uint32_t ms0 = t4_msrc(h0, t), ms1 = t4_msrc(h1, t);
                float n00 = t4_minf(ms0, t, 0), n01 = t4_minf(ms0, t, 1);
                float n10 = t4_minf(ms1, t, 0), n11 = t4_minf(ms1, t, 1);
                for (int c = 0; c < T; c++) {
                    float xa = X[c * SEG * 8 + b * 8 + 2 * t];
                    float xb = X[c * SEG * 8 + b * 8 + 2 * t + 1];
                    float sc = XS[c * SEG + b] * pw;
                    ra[c][0] += d0 * (sc * (float)acc[c][0]) -
                                dm0 * (n00 * xa + n01 * xb);
                    ra[c][1] += d1 * (sc * (float)acc[c][1]) -
                                dm1 * (n10 * xa + n11 * xb);
                }
            }
            for (int c = 0; c < T; c++) {
                float a0 = ra[c][0], a1 = ra[c][1];
                a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
                a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
                a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
                a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
                if (t == 0) {
                    float *yc = y + (size_t)c * N;
                    if (sb0 == 0) {
                        if (i0 < N) yc[i0] = ns == nb ? a0 : 0.0f + a0;
                        if (i1 < N) yc[i1] = ns == nb ? a1 : 0.0f + a1;
                    } else {
                        if (i0 < N) yc[i0] += a0;
                        if (i1 < N) yc[i1] += a1;
                    }
                }
            }
        }
        __syncthreads();
    }
}

#undef T4_PACK_WARP

/* 2 tokens per IMMA (opt-in int16 activations, LLM_Q4K_I16): the 8 B
 * columns carry 4 balanced radix-16 digits of token 2q (columns 0..3) and
 * of token 2q+1 (columns 4..7), so x is quantized to int16 per 256
 * super-block instead of int32.  Halves BT and the IMMA count of t4_runT,
 * halves the live accumulators, and the cross-lane reduction drops to one
 * shfl_xor 1: lanes t=0,1 hold token 2q (digit pairs 0,1), t=2,3 token
 * 2q+1.  Quantization error is ~2^-15 of the super-block max instead of
 * ~2^-31, so this stays outside the 1e-5 batch==incr parity contract. */
#define T2_LIM 30000.0f          /* 4 balanced digits reach 0x7777 = 30583 */

#define T2_PAIR(p) do { \
    uint2 w0 = *(const uint2 *)(B0 + 512 * (p)); \
    uint2 w1 = *(const uint2 *)(B1 + 512 * (p)); \
    uint32_t al[4] = { w0.x & 0x0f0f0f0fu, w1.x & 0x0f0f0f0fu, \
                       w0.y & 0x0f0f0f0fu, w1.y & 0x0f0f0f0fu }; \
    uint32_t ah[4] = { w0.x & 0xf0f0f0f0u, w1.x & 0xf0f0f0f0u, \
                       w0.y & 0xf0f0f0f0u, w1.y & 0xf0f0f0f0u }; \
    uint2 bb = BT[((q * SEG + b) * 4 + (p)) * 32 + lane]; \
    int c[4]; \
    T4_IMMA(c, al, bb, zero); \
    acc[0] += t4_scale(h0, 2 * (p)) * (c[0] + 16 * c[1]); \
    acc[1] += t4_scale(h1, 2 * (p)) * (c[2] + 16 * c[3]); \
    T4_IMMA(c, ah, bb, zero); \
    acc[0] += t4_scale(h0, 2 * (p) + 1) * (c[0] + 16 * c[1]); \
    acc[1] += t4_scale(h1, 2 * (p) + 1) * (c[2] + 16 * c[3]); \
} while (0)

template<int SEG, int T>
__device__ __forceinline__ void t4_runT2(const uint8_t *W, float *y, int N,
                                         const float *x, int K)
{
    __shared__ uint2 BT[(T / 2) * SEG * 4 * 32];
    __shared__ float X[T * SEG * 8];
    __shared__ float M[T * SEG * 8];
    __shared__ float QS[T * SEG];
    __shared__ float XS[T * SEG];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if ((((uintptr_t)W | (uintptr_t)x) & 15) != 0 || (blockDim.x & 31) != 0) {
        if (lane != 0)
            return;
        for (int c = 0; c < T; c++)
            for (int i = warp; i < N; i += nw)
                y[(size_t)c * N + i] = q4kr_row_dot(W, x + (size_t)c * K, i, nb);
        return;
    }
    int groups = (N + 15) / 16;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) >= groups)
        return;
    float pw = (t & 1) ? 256.0f : 1.0f;
    int zero = 0;
    for (int sb0 = 0; sb0 < nb; sb0 += SEG) {
        int ns = nb - sb0 < SEG ? nb - sb0 : SEG;
        for (int j = threadIdx.x; j < T * ns * 8; j += blockDim.x) {
            int c = j / (ns * 8), jj = j - c * ns * 8;
            const float4 *p = (const float4 *)(x + (size_t)c * K +
                                               sb0 * 256 + jj * 32);
            float s = 0.0f, m = 0.0f;
            for (int i = 0; i < 8; i++) {
                float4 v = p[i];
                s += (v.x + v.y) + (v.z + v.w);
                m = fmaxf(fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y))),
                          fmaxf(fabsf(v.z), fabsf(v.w)));
            }
            X[c * SEG * 8 + jj] = s;
            M[c * SEG * 8 + jj] = m;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < T * ns; e += blockDim.x) {
            int c = e / ns, b = e - c * ns;
            float m = 0.0f;
            for (int i = 0; i < 8; i++)
                m = fmaxf(m, M[c * SEG * 8 + b * 8 + i]);
            QS[c * SEG + b] = m > 0.0f ? T2_LIM / m : 0.0f;
            XS[c * SEG + b] = m / T2_LIM;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < (T / 2) * ns * 16; e += blockDim.x) {
            int q = e / (ns * 16), ee = e - q * ns * 16;
            int b = ee >> 4, p = (ee >> 2) & 3, tt = ee & 3;
            float qs0 = QS[(2 * q) * SEG + b];
            float qs1 = QS[(2 * q + 1) * SEG + b];
            const float *xl0 = x + (size_t)(2 * q) * K + sb0 * 256 +
                               b * 256 + (2 * p) * 32 + 8 * tt;
            const float *xl1 = xl0 + K;
            /* byte k of ev/od: digit 2k / 2k+1 of the low-nibble weight's
             * x (low nibble) and the high-nibble weight's x (high nibble);
             * only the low 2 bytes of each word carry the 4 digits */
            uint32_t ev0[8], od0[8], ev1[8], od1[8];
            for (int i = 0; i < 8; i++) {
                uint32_t l0 = ((uint32_t)__float2int_rn(xl0[i] * qs0) + 0x8888u) ^ 0x8888u;
                uint32_t h0 = ((uint32_t)__float2int_rn(xl0[i + 32] * qs0) + 0x8888u) ^ 0x8888u;
                uint32_t l1 = ((uint32_t)__float2int_rn(xl1[i] * qs1) + 0x8888u) ^ 0x8888u;
                uint32_t h1 = ((uint32_t)__float2int_rn(xl1[i + 32] * qs1) + 0x8888u) ^ 0x8888u;
                ev0[i] = (l0 & 0x0f0fu) | ((h0 << 4) & 0xf0f0u);
                od0[i] = ((l0 >> 4) & 0x0f0fu) | (h0 & 0xf0f0u);
                ev1[i] = (l1 & 0x0f0fu) | ((h1 << 4) & 0xf0f0u);
                od1[i] = ((l1 >> 4) & 0x0f0fu) | (h1 & 0xf0f0u);
            }
            for (int n = 0; n < 8; n++) {
                const uint32_t *v = (n & 1) ? ((n >> 2) ? od1 : od0)
                                            : ((n >> 2) ? ev1 : ev0);
                uint32_t by = (uint32_t)((n >> 1) & 1);
                uint32_t sel = by | ((4 + by) << 4);
                uint32_t b0 = __byte_perm(__byte_perm(v[0], v[1], sel),
                                          __byte_perm(v[2], v[3], sel), 0x5410u);
                uint32_t b1 = __byte_perm(__byte_perm(v[4], v[5], sel),
                                          __byte_perm(v[6], v[7], sel), 0x5410u);
                BT[((q * SEG + b) * 4 + p) * 32 + n * 4 + tt] = make_uint2(b0, b1);
            }
        }
        __syncthreads();
        for (int lg = warp; lg < groups; lg += nw) {
            int i0 = lg * 16 + g, i1 = i0 + 8;
            float ra[T / 2][2];
            for (int q = 0; q < T / 2; q++)
                ra[q][0] = ra[q][1] = 0.0f;
            for (int b = 0; b < ns; b++) {
                const uint8_t *G = W + ((size_t)lg * nb + sb0 + b) * 2304;
                uint4 h0 = *((const uint4 *)G + g);
                uint4 h1 = *((const uint4 *)G + g + 8);
                const uint8_t *B0 = G + 256 + lane * 8;
                const uint8_t *B1 = B0 + 256;
                float d0 = qk_h2f_hw(h0.x & 0xffffu);
                float dm0 = qk_h2f_hw(h0.x >> 16);
                float d1 = qk_h2f_hw(h1.x & 0xffffu);
                float dm1 = qk_h2f_hw(h1.x >> 16);
                for (int q = 0; q < T / 2; q++) {
                    int acc[2] = { 0, 0 };
                    T2_PAIR(0);
                    T2_PAIR(1);
                    T2_PAIR(2);
                    T2_PAIR(3);
                    /* this lane's token of the pair; u picks its digit pair
                     * (C cols 2t,2t+1 = digit pair u of that token's 4) and
                     * its min-correction quarter (sub-blocks 4u..4u+3); the
                     * shfl_xor 1 sums the two digit pairs of each token */
                    int tok = 2 * q + (t >> 1), u = t & 1;
                    float mt0 = 0.0f, mt1 = 0.0f;
                    for (int j = 4 * u; j < 4 * u + 4; j++) {
                        float xs = X[tok * SEG * 8 + b * 8 + j];
                        mt0 += t4_min(h0, j >> 1, j & 1) * xs;
                        mt1 += t4_min(h1, j >> 1, j & 1) * xs;
                    }
                    float sc = XS[tok * SEG + b] * pw;
                    ra[q][0] += d0 * (sc * (float)acc[0]) - dm0 * mt0;
                    ra[q][1] += d1 * (sc * (float)acc[1]) - dm1 * mt1;
                }
            }
            for (int q = 0; q < T / 2; q++) {
                float a0 = ra[q][0], a1 = ra[q][1];
                a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
                a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
                if ((t & 1) == 0) {
                    float *yc = y + (size_t)(2 * q + (t >> 1)) * N;
                    if (i0 < N)
                        yc[i0] = sb0 ? yc[i0] + a0 : a0;
                    if (i1 < N)
                        yc[i1] = sb0 ? yc[i1] + a1 : a1;
                }
            }
        }
        __syncthreads();
    }
}

extern "C" {

#ifdef KUDACC_PORTABLE
/* Portable path for device compilers without tensor-core lowering (kudacc
 * defines KUDACC_PORTABLE): one warp per row, grid-stride.  Lane L owns quant
 * bytes [4L,4L+4) of the super-block, so a warp reads all 128 quant bytes and
 * all 256 activations as contiguous runs; the one-thread-per-row form made
 * adjacent threads read rows nb*144 apart, one byte at a time.  The mma
 * wrappers below stay the nvcc fast path.  blockDim.x must be a multiple
 * of 32. */
// v3d_grid_stride
#ifndef KUDACC_QC
#if defined(KUDACC_AMDGPU) || defined(KUDACC_VK)
/* Branchless 6-bit scale/min decode for the two sub-blocks this lane owns.
 * The generic qk_scale_min() reads bytes from global memory with a
 * lane-divergent branch; the whole 16-byte block header is already here, so
 * decode both j<4 and j>=4 forms and select by p>>1. */
static inline __device__ void q4k_scale_pair(uint32_t w0, uint32_t w1,
        uint32_t w2, int p, float *s0, float *m0, float *s1, float *m1)
{
    int sh = 8 * (2 * (p & 1));
    uint32_t ls0 = (w0 >> sh) & 63u, lm0 = (w1 >> sh) & 63u;
    uint32_t ls1 = (w0 >> (sh + 8)) & 63u, lm1 = (w1 >> (sh + 8)) & 63u;
    uint32_t b0 = (w2 >> sh) & 0xffu, bm0 = (w0 >> sh) & 0xffu;
    uint32_t bn0 = (w1 >> sh) & 0xffu;
    uint32_t hs0 = (b0 & 15u) | ((bm0 >> 6) << 4);
    uint32_t hm0 = (b0 >> 4) | ((bn0 >> 6) << 4);
    b0 = (w2 >> (sh + 8)) & 0xffu; bm0 = (w0 >> (sh + 8)) & 0xffu;
    bn0 = (w1 >> (sh + 8)) & 0xffu;
    uint32_t hs1 = (b0 & 15u) | ((bm0 >> 6) << 4);
    uint32_t hm1 = (b0 >> 4) | ((bn0 >> 6) << 4);
    uint32_t mask = -(uint32_t)(p >> 1);
    *s0 = (float)((ls0 & ~mask) | (hs0 & mask));
    *m0 = (float)((lm0 & ~mask) | (hm0 & mask));
    *s1 = (float)((ls1 & ~mask) | (hs1 & mask));
    *m1 = (float)((lm1 & ~mask) | (hm1 & mask));
}
#endif
#ifndef KUDACC_V3D
__global__ void q4k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N;
         row += nw) {
        const uint8_t *rowp = W + (size_t)row * nb * 144;
        float acc = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + b * 144;
#if defined(KUDACC_AMDGPU) || defined(KUDACC_VK)
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
#else
            float d = qk_h2f(qk_rd16(blk));
            float dmin = qk_h2f(qk_rd16(blk + 2));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            qk_scale_min(blk + 4, 2 * p, &s0, &m0);
            qk_scale_min(blk + 4, 2 * p + 1, &s1, &m1);
#endif
            float ds0 = d * s0, mm0 = dmin * m0;
            float ds1 = d * s1, mm1 = dmin * m1;
            const float *xb = x + b * 256 + 64 * p + off;
            float4 a = *(const float4 *)xb;
            float4 c = *(const float4 *)(xb + 32);
            acc += (ds0 * (float)(q & 0xFu) - mm0) * a.x;
            acc += (ds1 * (float)((q >> 4) & 0xFu) - mm1) * c.x;
            acc += (ds0 * (float)((q >> 8) & 0xFu) - mm0) * a.y;
            acc += (ds1 * (float)((q >> 12) & 0xFu) - mm1) * c.y;
            acc += (ds0 * (float)((q >> 16) & 0xFu) - mm0) * a.z;
            acc += (ds1 * (float)((q >> 20) & 0xFu) - mm1) * c.z;
            acc += (ds0 * (float)((q >> 24) & 0xFu) - mm0) * a.w;
            acc += (ds1 * (float)(q >> 28) - mm1) * c.w;
        }
        for (int k = 16; k > 0; k >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k);
        if (lane == 0)
            y[row] = acc;
    }
}
#else
/* V3D CSD CL route: no warp shuffle, so the engine-contract q4k_gemv name
 * carries the scalar one-thread-per-row word-dot body (the q4k_gemvr8s1
 * form); the warp body above stays the Orin/RV path. */
// v3d_grid_stride
__global__ void q4k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    int nb = K / 256;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x)
        y[i] = q4k_row_dot(W + (size_t)i * nb * 144, x, nb);
}
#endif /* KUDACC_V3D */
// v3d_grid_stride
/* gfx1151: the portable r8s1 body is one row per thread; the warp-per-row
 * q4k_gemv above is coalesced and wins on decode. */
#ifndef KUDACC_AMDGPU
__global__ void q4k_gemvr8s1(const uint8_t *W, const float *x, float *y,
                             int N, int K)
{
    int nb = K / 256;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x)
        y[i] = q4k_row_dot(W + (size_t)i * nb * 144, x, nb);
}
#endif /* KUDACC_AMDGPU */

#ifdef KUDACC_AMDGPU
/* gfx1151 16-row interleaved layout: [row-group][super-block][row][144B].
 * All 16 warps of a block then read one contiguous 2304-byte run per block
 * instead of 16 streams 1152 bytes apart.  q4k_repack16() builds the layout
 * on the host before upload (the LLM keeps only Q4K matmul tensors in it). */
__global__ void q4k_gemv16(const uint8_t *W, const float *x, float *y,
                           int N, int K)
{
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N;
         row += nw) {
        int rg = row >> 4, ri = row & 15;
        const uint8_t *rowp = W + ((size_t)rg * nb * 16 + ri) * 144;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + (size_t)b * 2304;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            float ds0 = d * s0, mm0 = dmin * m0;
            float ds1 = d * s1, mm1 = dmin * m1;
            const float *xb = x + b * 256 + 64 * p + off;
            float4 a = *(const float4 *)xb;
            float4 c = *(const float4 *)(xb + 32);
            acc += (ds0 * (float)(q & 0xFu) - mm0) * a.x;
            acc += (ds1 * (float)((q >> 4) & 0xFu) - mm1) * c.x;
            acc += (ds0 * (float)((q >> 8) & 0xFu) - mm0) * a.y;
            acc += (ds1 * (float)((q >> 12) & 0xFu) - mm1) * c.y;
            acc += (ds0 * (float)((q >> 16) & 0xFu) - mm0) * a.z;
            acc += (ds1 * (float)((q >> 20) & 0xFu) - mm1) * c.z;
            acc += (ds0 * (float)((q >> 24) & 0xFu) - mm0) * a.w;
            acc += (ds1 * (float)(q >> 28) - mm1) * c.w;
        }
        for (int k = 16; k > 0; k >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k);
        if (lane == 0)
            y[row] = acc;
    }
}
#endif /* KUDACC_AMDGPU */

#if defined(KUDACC_AMDGPU) || defined(KUDACC_VK)
static inline __device__ float q4k_warp_lane_acc(const uint8_t *W,
                                                 const float *x, int row,
                                                 int nb, int lane,
                                                 int p, int off)
{
    const uint8_t *rowp = W + (size_t)row * nb * 144;
    float acc = 0.0f;
#pragma unroll 2
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = rowp + b * 144;
        uint4 hd = *(const uint4 *)blk;
        float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
        float dmin = qk_h2f((uint16_t)(hd.x >> 16));
        uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
        float s0, m0, s1, m1;
        q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
        float ds0 = d * s0, mm0 = dmin * m0;
        float ds1 = d * s1, mm1 = dmin * m1;
        const float *xb = x + b * 256 + 64 * p + off;
        float4 a = *(const float4 *)xb;
        float4 c = *(const float4 *)(xb + 32);
        acc += (ds0 * (float)(q & 0xFu) - mm0) * a.x;
        acc += (ds1 * (float)((q >> 4) & 0xFu) - mm1) * c.x;
        acc += (ds0 * (float)((q >> 8) & 0xFu) - mm0) * a.y;
        acc += (ds1 * (float)((q >> 12) & 0xFu) - mm1) * c.y;
        acc += (ds0 * (float)((q >> 16) & 0xFu) - mm0) * a.z;
        acc += (ds1 * (float)((q >> 20) & 0xFu) - mm1) * c.z;
        acc += (ds0 * (float)((q >> 24) & 0xFu) - mm0) * a.w;
        acc += (ds1 * (float)(q >> 28) - mm1) * c.w;
    }
    return acc;
}

/* Portable fused q/k/v or gate/up: one row per warp over the concatenation
 * of up to three row-major Q4_K matrices.  The engine's w_gemv_n launches it
 * with warps = total rows; one launch keeps the memory pipe busy instead of
 * three short kernels.  Static per-branch SSBO dispatch avoids GLSL multi-
 * buffer ternary loads while keeping the warp reduction top-level convergent. */
__global__ void q4k_gemv3p(const uint8_t *W0, float *y0, int N0,
                           const uint8_t *W1, float *y1, int N1,
                           const uint8_t *W2, float *y2, int N2,
                           const float *x, int K)
{
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    int total = N0 + N1 + N2;
    for (int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; r < total;
         r += nw) {
        float acc = 0.0f;
        if (r < N0)
            acc = q4k_warp_lane_acc(W0, x, r, nb, lane, p, off);
        else if (r < N0 + N1)
            acc = q4k_warp_lane_acc(W1, x, r - N0, nb, lane, p, off);
        else
            acc = q4k_warp_lane_acc(W2, x, r - N0 - N1, nb, lane, p, off);
        for (int k = 16; k > 0; k >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k);
        if (lane == 0) {
            if (r < N0)
                y0[r] = acc;
            else if (r < N0 + N1)
                y1[r - N0] = acc;
            else
                y2[r - N0 - N1] = acc;
        }
    }
}
#endif /* KUDACC_AMDGPU || KUDACC_VK */

#ifdef KUDACC_AMDGPU

#define Q4K_ACC8(acc, q, A, C, ds0, mm0, ds1, mm1) do { \
    (acc) += ((ds0) * (float)((q) & 0xFu) - (mm0)) * (A).x; \
    (acc) += ((ds1) * (float)(((q) >> 4) & 0xFu) - (mm1)) * (C).x; \
    (acc) += ((ds0) * (float)(((q) >> 8) & 0xFu) - (mm0)) * (A).y; \
    (acc) += ((ds1) * (float)(((q) >> 12) & 0xFu) - (mm1)) * (C).y; \
    (acc) += ((ds0) * (float)(((q) >> 16) & 0xFu) - (mm0)) * (A).z; \
    (acc) += ((ds1) * (float)(((q) >> 20) & 0xFu) - (mm1)) * (C).z; \
    (acc) += ((ds0) * (float)(((q) >> 24) & 0xFu) - (mm0)) * (A).w; \
    (acc) += ((ds1) * (float)((q) >> 28) - (mm1)) * (C).w; \
} while (0)

/* RMSNorm (shared) + paired q/k GEMV + interleaved RoPE, with optional v:
 * params (W0,y0,N0,W1,y1,N1,W2,y2,N2,x,gamma,xn_out,K,eps,pos0,base,ff,hd).
 * Row pairs (2j,2j+1) of the first two matrices are rotated in place. */
__global__ void q4k_qkv_norm_rope(const uint8_t *W0, float *y0, int N0,
                                  const uint8_t *W1, float *y1, int N1,
                                  const uint8_t *W2, float *y2, int N2,
                                  const float *x, const float *gamma,
                                  float *xn_out, int K, float eps,
                                  int pos0, float base, const float *ff,
                                  int hd, int kv_half, const float *ropecs)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    __shared__ float ctab[64], stab[64];
    int tid = threadIdx.x;
    int lane_t = tid & 31, wid = tid >> 5;
    const float4 *x4 = (const float4 *)x;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)xs;
    int n4 = K >> 2;
    int bd = (int)blockDim.x;
    if (n4 <= 2 * bd) {
        float4 w0, w1;
        int h0 = tid < n4, h1 = tid + bd < n4;
        float ss = 0.0f;
        if (h0) {
            w0 = x4[tid];
            ss += w0.x * w0.x + w0.y * w0.y + w0.z * w0.z + w0.w * w0.w;
        }
        if (h1) {
            w1 = x4[tid + bd];
            ss += w1.x * w1.x + w1.y * w1.y + w1.z * w1.z + w1.w * w1.w;
        }
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane_t == 0) red[wid] = ss;
        __syncthreads();
        int nw_t = (bd + 31) >> 5;
        float tot = 0.0f;
        for (int w = 0; w < nw_t; w++) tot += red[w];
        float inv = rsqrtf(tot / (float)K + eps);
        if (h0) {
            float4 g = g4[tid];
            float4 v = make_float4(w0.x * inv * g.x, w0.y * inv * g.y,
                                   w0.z * inv * g.z, w0.w * inv * g.w);
            s4[tid] = v;
            if (blockIdx.x == 0 && xn_out) ((float4 *)xn_out)[tid] = v;
        }
        if (h1) {
            int j = tid + bd;
            float4 g = g4[j];
            float4 v = make_float4(w1.x * inv * g.x, w1.y * inv * g.y,
                                   w1.z * inv * g.z, w1.w * inv * g.w);
            s4[j] = v;
            if (blockIdx.x == 0 && xn_out) ((float4 *)xn_out)[j] = v;
        }
    } else {
    float ss = 0.0f;
    for (int j = tid; j < n4; j += bd) {
        float4 w = x4[j];
        s4[j] = w;
        ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane_t == 0) red[wid] = ss;
    __syncthreads();
    int nw_t = (bd + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nw_t; w++) tot += red[w];
    float inv = rsqrtf(tot / (float)K + eps);
    for (int j = tid; j < n4; j += bd) {
        float4 w = s4[j];
        float4 g = g4[j];
        float4 v = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                               w.z * inv * g.z, w.w * inv * g.w);
        s4[j] = v;
        if (blockIdx.x == 0 && xn_out) ((float4 *)xn_out)[j] = v;
    }
    }
    {
        int half_t = hd >> 1;
        if (half_t > 64) half_t = 64;
        if (tid < half_t) {
            if (ropecs) {
                int bo = pos0 * hd;
                ctab[tid] = ropecs[bo + tid];
                stab[tid] = ropecs[bo + (hd >> 1) + tid];
            } else {
                float freq = powf(base, -(float)(2 * tid) / (float)hd);
                if (ff)
                    freq /= ff[tid];
                float ang = (float)pos0 * freq;
                ctab[tid] = cosf(ang);
                stab[tid] = sinf(ang);
            }
        }
    }
    __syncthreads();

    int nb = K / 256;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    int P0 = (N0 + 1) / 2, P1 = (N1 + 1) / 2, P2 = (N2 + 1) / 2;
    int total = P0 + P1 + P2;
    int half = hd >> 1;
    for (int u = (blockIdx.x * blockDim.x + tid) >> 5; u < total; u += nw) {
        const uint8_t *W; float *y; int n, r0, local;
        if (u < P0) { W = W0; y = y0; n = N0; local = u; r0 = u * 2; }
        else if (u < P0 + P1) {
            W = W1; y = y1; n = N1; local = u - P0; r0 = local * 2;
        } else {
            W = W2; y = y2; n = N2; local = u - P0 - P1; r0 = local * 2;
        }
        int r1 = r0 + 1;
        int has2 = r1 < n;
        const uint8_t *p0 = W + (size_t)r0 * nb * 144;
        const uint8_t *p1 = has2 ? W + (size_t)r1 * nb * 144 : p0;
        float a0 = 0.0f, a1 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xb = xs + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            const uint8_t *b0 = p0 + b * 144;
            uint4 h0 = *(const uint4 *)b0;
            float d0 = qk_h2f((uint16_t)(h0.x & 0xffffu));
            float dm0 = qk_h2f((uint16_t)(h0.x >> 16));
            uint32_t q0 = *(const uint32_t *)(b0 + 16 + lane * 4);
            float s00, m00, s01, m01;
            q4k_scale_pair(h0.y, h0.z, h0.w, p, &s00, &m00, &s01, &m01);
            Q4K_ACC8(a0, q0, A, C, d0 * s00, dm0 * m00, d0 * s01, dm0 * m01);
            const uint8_t *b1 = p1 + b * 144;
            uint4 h1 = *(const uint4 *)b1;
            float d1 = qk_h2f((uint16_t)(h1.x & 0xffffu));
            float dm1 = qk_h2f((uint16_t)(h1.x >> 16));
            uint32_t q1 = *(const uint32_t *)(b1 + 16 + lane * 4);
            float s10, m10, s11, m11;
            q4k_scale_pair(h1.y, h1.z, h1.w, p, &s10, &m10, &s11, &m11);
            Q4K_ACC8(a1, q1, A, C, d1 * s10, dm1 * m10, d1 * s11, dm1 * m11);
        }
        for (int k = 16; k > 0; k >>= 1) {
            a0 += __shfl_down_sync(0xffffffffu, a0, k);
            a1 += __shfl_down_sync(0xffffffffu, a1, k);
        }
        if (lane == 0) {
            if (u < P0 + P1) {
                if (has2) {
                    int j = local % half;
                    float c, s;
                    if (half <= 64) {
                        c = ctab[j];
                        s = stab[j];
                    } else {
                        float freq = powf(base, -(float)(2 * j) / (float)hd);
                        if (ff)
                            freq /= ff[j];
                        float ang = (float)pos0 * freq;
                        c = cosf(ang); s = sinf(ang);
                    }
                    float v0 = a0 * c - a1 * s;
                    float v1 = a0 * s + a1 * c;
                    if (u < P0) { y0[r0] = v0; y0[r1] = v1; }
                    else { qk_store_f16(y1, r0, v0, kv_half); qk_store_f16(y1, r1, v1, kv_half); }
                } else {
                    if (u < P0) y0[r0] = a0;
                    else qk_store_f16(y1, r0, a0, kv_half);
                }
            } else {
                qk_store_f16(y2, r0, a0, kv_half);
                if (has2) qk_store_f16(y2, r1, a1, kv_half);
            }
        }
    }
}





__global__ void q4k_qkv_q6v_norm_rope(const uint8_t *W0, float *y0, int N0,
                                  const uint8_t *W1, float *y1, int N1,
                                  const uint8_t *W2, float *y2, int N2,
                                  const float *x, const float *gamma,
                                  float *xn_out, int K, float eps,
                                  int pos0, float base, const float *ff,
                                  int hd, int kv_half, const float *ropecs)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    __shared__ float ctab[64], stab[64];
    int tid = threadIdx.x;
    int lane_t = tid & 31, wid = tid >> 5;
    const float4 *x4 = (const float4 *)x;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)xs;
    int n4 = K >> 2;
    int bd = (int)blockDim.x;
    if (n4 <= 2 * bd) {
        float4 w0, w1;
        int h0 = tid < n4, h1 = tid + bd < n4;
        float ss = 0.0f;
        if (h0) {
            w0 = x4[tid];
            ss += w0.x * w0.x + w0.y * w0.y + w0.z * w0.z + w0.w * w0.w;
        }
        if (h1) {
            w1 = x4[tid + bd];
            ss += w1.x * w1.x + w1.y * w1.y + w1.z * w1.z + w1.w * w1.w;
        }
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane_t == 0) red[wid] = ss;
        __syncthreads();
        int nw_t = (bd + 31) >> 5;
        float tot = 0.0f;
        for (int w = 0; w < nw_t; w++) tot += red[w];
        float inv = rsqrtf(tot / (float)K + eps);
        if (h0) {
            float4 g = g4[tid];
            float4 v = make_float4(w0.x * inv * g.x, w0.y * inv * g.y,
                                   w0.z * inv * g.z, w0.w * inv * g.w);
            s4[tid] = v;
            if (blockIdx.x == 0 && xn_out) ((float4 *)xn_out)[tid] = v;
        }
        if (h1) {
            int j = tid + bd;
            float4 g = g4[j];
            float4 v = make_float4(w1.x * inv * g.x, w1.y * inv * g.y,
                                   w1.z * inv * g.z, w1.w * inv * g.w);
            s4[j] = v;
            if (blockIdx.x == 0 && xn_out) ((float4 *)xn_out)[j] = v;
        }
    } else {
    float ss = 0.0f;
    for (int j = tid; j < n4; j += bd) {
        float4 w = x4[j];
        s4[j] = w;
        ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane_t == 0) red[wid] = ss;
    __syncthreads();
    int nw_t = (bd + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nw_t; w++) tot += red[w];
    float inv = rsqrtf(tot / (float)K + eps);
    for (int j = tid; j < n4; j += bd) {
        float4 w = s4[j];
        float4 g = g4[j];
        float4 v = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                               w.z * inv * g.z, w.w * inv * g.w);
        s4[j] = v;
        if (blockIdx.x == 0 && xn_out) ((float4 *)xn_out)[j] = v;
    }
    }
    {
        int half_t = hd >> 1;
        if (half_t > 64) half_t = 64;
        if (tid < half_t) {
            if (ropecs) {
                int bo = pos0 * hd;
                ctab[tid] = ropecs[bo + tid];
                stab[tid] = ropecs[bo + (hd >> 1) + tid];
            } else {
                float freq = powf(base, -(float)(2 * tid) / (float)hd);
                if (ff)
                    freq /= ff[tid];
                float ang = (float)pos0 * freq;
                ctab[tid] = cosf(ang);
                stab[tid] = sinf(ang);
            }
        }
    }
    __syncthreads();

    int nb = K / 256;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    int P0 = (N0 + 1) / 2, P1 = (N1 + 1) / 2;
    int q4total = P0 + P1;
    int N2a = N2 < 0 ? -N2 : 0;
    int total = q4total + N2a;
    int half = hd >> 1;
    for (int u = (blockIdx.x * blockDim.x + tid) >> 5; u < total; u += nw) {
        if (u < q4total) {
            const uint8_t *W; float *y; int n, r0, local;
            if (u < P0) { W = W0; y = y0; n = N0; local = u; r0 = u * 2; }
            else { W = W1; y = y1; n = N1; local = u - P0; r0 = local * 2; }
            int r1 = r0 + 1;
            int has2 = r1 < n;
            const uint8_t *p0 = W + (size_t)r0 * nb * 144;
            const uint8_t *p1 = has2 ? W + (size_t)r1 * nb * 144 : p0;
            float a0 = 0.0f, a1 = 0.0f;
            for (int b = 0; b < nb; b++) {
                const float *xb = xs + b * 256 + 64 * p + off;
                float4 A = *(const float4 *)xb;
                float4 C = *(const float4 *)(xb + 32);
                const uint8_t *b0 = p0 + b * 144;
                uint4 h0 = *(const uint4 *)b0;
                float d0 = qk_h2f((uint16_t)(h0.x & 0xffffu));
                float dm0 = qk_h2f((uint16_t)(h0.x >> 16));
                uint32_t q0 = *(const uint32_t *)(b0 + 16 + lane * 4);
                float s00, m00, s01, m01;
                q4k_scale_pair(h0.y, h0.z, h0.w, p, &s00, &m00, &s01, &m01);
                Q4K_ACC8(a0, q0, A, C, d0 * s00, dm0 * m00, d0 * s01, dm0 * m01);
                const uint8_t *b1 = p1 + b * 144;
                uint4 h1 = *(const uint4 *)b1;
                float d1 = qk_h2f((uint16_t)(h1.x & 0xffffu));
                float dm1 = qk_h2f((uint16_t)(h1.x >> 16));
                uint32_t q1 = *(const uint32_t *)(b1 + 16 + lane * 4);
                float s10, m10, s11, m11;
                q4k_scale_pair(h1.y, h1.z, h1.w, p, &s10, &m10, &s11, &m11);
                Q4K_ACC8(a1, q1, A, C, d1 * s10, dm1 * m10, d1 * s11, dm1 * m11);
            }
            for (int k2 = 16; k2 > 0; k2 >>= 1) {
                a0 += __shfl_down_sync(0xffffffffu, a0, k2);
                a1 += __shfl_down_sync(0xffffffffu, a1, k2);
            }
            if (lane == 0) {
                if (has2) {
                    int j = local % half;
                    float c, s;
                    if (half <= 64) { c = ctab[j]; s = stab[j]; }
                    else {
                        float freq = powf(base, -(float)(2 * j) / (float)hd);
                        if (ff) freq /= ff[j];
                        float ang = (float)pos0 * freq;
                        c = cosf(ang); s = sinf(ang);
                    }
                    float v0 = a0 * c - a1 * s;
                    float v1 = a0 * s + a1 * c;
                    if (u < P0) { y0[r0] = v0; y0[r1] = v1; }
                    else { qk_store_f16(y1, r0, v0, kv_half); qk_store_f16(y1, r1, v1, kv_half); }
                } else {
                    if (u < P0) y0[r0] = a0;
                    else qk_store_f16(y1, r0, a0, kv_half);
                }
            }
        } else {
            int row = u - q4total;
            int c = lane >> 4;
            int k = lane & 15;
            int ck = k >> 3;
            int kk = k & 7;
            int fo = 2 * (kk >> 2);
            int is = ck * 8 + (kk >> 1);
            const uint8_t *rowp = W2 + (size_t)row * nb * 210;
            float acc = 0.0f;
            for (int b = 0; b < nb; b += 2) {
                int bb = b + c;
                if (bb >= nb) continue;
                const uint8_t *blk = rowp + (size_t)bb * 210;
                float d = qk_h2f(qk_rd16(blk + 208));
                uint32_t q0 = *(const uint32_t *)(blk + k * 8);
                uint32_t q1 = *(const uint32_t *)(blk + k * 8 + 4);
                uint32_t h0 = *(const uint32_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31));
                uint32_t h1 = *(const uint32_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31) + 4);
                float s0 = d * (float)((const int8_t *)blk)[192 + is];
                float s1 = d * (float)((const int8_t *)blk)[196 + is];
                const float *xb = xs + (size_t)bb * 256 + ck * 128 + kk * 8;
                float4 x0 = *(const float4 *)xb;
                float4 x1 = *(const float4 *)(xb + 4);
                float4 x2 = *(const float4 *)(xb + 64);
                float4 x3 = *(const float4 *)(xb + 68);
                float dl = 0.0f, dh = 0.0f;
                int uu;
#define QQ4(qw, hw, sh, xv) { uu = (int)(((qw) >> (sh)) & 15u) | \
                    ((int)(((hw) >> (sh)) & 3u) << 4); dl += (float)(uu - 32) * (xv); }
                QQ4(q0, h0 >> fo, 0, x0.x)
                QQ4(q0, h0 >> fo, 8, x0.y)
                QQ4(q0, h0 >> fo, 16, x0.z)
                QQ4(q0, h0 >> fo, 24, x0.w)
                QQ4(q1, h1 >> fo, 0, x1.x)
                QQ4(q1, h1 >> fo, 8, x1.y)
                QQ4(q1, h1 >> fo, 16, x1.z)
                QQ4(q1, h1 >> fo, 24, x1.w)
#undef QQ4
#define QQ4H(qw, hw, sh, xv) { uu = (int)(((qw) >> ((sh) + 4)) & 15u) | \
                    ((int)(((hw) >> ((sh) + 4)) & 3u) << 4); dh += (float)(uu - 32) * (xv); }
                QQ4H(q0, h0 >> fo, 0, x2.x)
                QQ4H(q0, h0 >> fo, 8, x2.y)
                QQ4H(q0, h0 >> fo, 16, x2.z)
                QQ4H(q0, h0 >> fo, 24, x2.w)
                QQ4H(q1, h1 >> fo, 0, x3.x)
                QQ4H(q1, h1 >> fo, 8, x3.y)
                QQ4H(q1, h1 >> fo, 16, x3.z)
                QQ4H(q1, h1 >> fo, 24, x3.w)
#undef QQ4H
                acc += s0 * dl + s1 * dh;
            }
            for (int k2 = 16; k2 > 0; k2 >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, k2);
            if (lane == 0) qk_store_f16(y2, row, acc, kv_half);
        }
    }
}

/* Residual-add epilogue raw Q4_K GEMV: res[row] += dot(W[row], x). */
__global__ void q4k_gemv_res(const uint8_t *W, const float *x, float *res,
                             int N, int K)
{
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N;
         row += nw) {
        const uint8_t *rowp = W + (size_t)row * nb * 144;
        float acc = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + b * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            float ds0 = d * s0, mm0 = dmin * m0;
            float ds1 = d * s1, mm1 = dmin * m1;
            const float *xb = x + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            acc += (ds0 * (float)(q & 0xFu) - mm0) * A.x;
            acc += (ds1 * (float)((q >> 4) & 0xFu) - mm1) * C.x;
            acc += (ds0 * (float)((q >> 8) & 0xFu) - mm0) * A.y;
            acc += (ds1 * (float)((q >> 12) & 0xFu) - mm1) * C.y;
            acc += (ds0 * (float)((q >> 16) & 0xFu) - mm0) * A.z;
            acc += (ds1 * (float)((q >> 20) & 0xFu) - mm1) * C.z;
            acc += (ds0 * (float)((q >> 24) & 0xFu) - mm0) * A.w;
            acc += (ds1 * (float)(q >> 28) - mm1) * C.w;
        }
        for (int k = 16; k > 0; k >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k);
        if (lane == 0)
            res[row] += acc;
    }
}

/* Two-row-pair Q4_K residual GEMV: shares x loads between two rows. */

/* Wide-load Q4_K residual: four blocks per warp, eight lanes per block,
 * each lane loads a 128-bit q chunk. */
__global__ void q4k_gemv_res_wide(const uint8_t *W, const float *x, float *res,
                                  int N, int K)
{
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int bl = lane >> 3;
    int j = lane & 7;
    int p = j >> 1;
    int h = j & 1;
    for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N;
         row += nw) {
        const uint8_t *rowp = W + (size_t)row * nb * 144;
        float acc = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
            int bb = b0 + bl;
            const uint8_t *blk = rowp + (size_t)bb * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint4 q4 = *(const uint4 *)(blk + 16 + j * 16);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            float ds0 = d * s0, mm0 = dmin * m0;
            float ds1 = d * s1, mm1 = dmin * m1;
            const float *xl = x + (size_t)bb * 256 + 64 * p + 16 * h;
            const float *xh = xl + 32;
#define Q4W(acc, qw, off) do { \
                float4 av = *(const float4 *)(xl + (off)); \
                float4 cv = *(const float4 *)(xh + (off)); \
                acc += (ds0 * (float)((qw) & 0xFu) - mm0) * av.x; \
                acc += (ds1 * (float)(((qw) >> 4) & 0xFu) - mm1) * cv.x; \
                acc += (ds0 * (float)(((qw) >> 8) & 0xFu) - mm0) * av.y; \
                acc += (ds1 * (float)(((qw) >> 12) & 0xFu) - mm1) * cv.y; \
                acc += (ds0 * (float)(((qw) >> 16) & 0xFu) - mm0) * av.z; \
                acc += (ds1 * (float)(((qw) >> 20) & 0xFu) - mm1) * cv.z; \
                acc += (ds0 * (float)(((qw) >> 24) & 0xFu) - mm0) * av.w; \
                acc += (ds1 * (float)((qw) >> 28) - mm1) * cv.w; \
            } while (0)
            Q4W(acc, q4.x, 0);
            Q4W(acc, q4.y, 4);
            Q4W(acc, q4.z, 8);
            Q4W(acc, q4.w, 12);
#undef Q4W
        }
        for (int k = 16; k > 0; k >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k);
        if (lane == 0)
            res[row] += acc;
    }
}

/* RMSNorm (single row, in shared) + fused Q4_K GEMV over up to three raw
 * row-major matrices.  Every block rebuilds the normalized activation in
 * shared memory; block 0 also stores it to xn_out when non-NULL. */
__global__ void q4k_gemv3p_norm(const uint8_t *W0, float *y0, int N0,
                                const uint8_t *W1, float *y1, int N1,
                                const uint8_t *W2, float *y2, int N2,
                                const float *x, const float *gamma,
                                float *xn_out, int K, float eps)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    int tid = threadIdx.x;
    int lane_t = tid & 31, wid = tid >> 5;
    const float4 *x4 = (const float4 *)x;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)xs;
    int n4 = K >> 2;
    float ss = 0.0f;
    for (int j = tid; j < n4; j += blockDim.x) {
        float4 w = x4[j];
        s4[j] = w;
        ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane_t == 0)
        red[wid] = ss;
    __syncthreads();
    int nw_t = (blockDim.x + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nw_t; w++)
        tot += red[w];
    float inv = rsqrtf(tot / (float)K + eps);
    for (int j = tid; j < n4; j += blockDim.x) {
        float4 w = s4[j];
        float4 g = g4[j];
        float4 v = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                               w.z * inv * g.z, w.w * inv * g.w);
        s4[j] = v;
        if (blockIdx.x == 0 && xn_out)
            ((float4 *)xn_out)[j] = v;
    }
    __syncthreads();

    int nb = K / 256;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    int total = N0 + N1 + N2;
    for (int r = (blockIdx.x * blockDim.x + tid) >> 5; r < total; r += nw) {
        const uint8_t *W; float *y; int row;
        if (r < N0) { W = W0; y = y0; row = r; }
        else if (r < N0 + N1) { W = W1; y = y1; row = r - N0; }
        else { W = W2; y = y2; row = r - N0 - N1; }
        const uint8_t *rowp = W + (size_t)row * nb * 144;
        float acc = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + b * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            float ds0 = d * s0, mm0 = dmin * m0;
            float ds1 = d * s1, mm1 = dmin * m1;
            const float *xb = xs + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            acc += (ds0 * (float)(q & 0xFu) - mm0) * A.x;
            acc += (ds1 * (float)((q >> 4) & 0xFu) - mm1) * C.x;
            acc += (ds0 * (float)((q >> 8) & 0xFu) - mm0) * A.y;
            acc += (ds1 * (float)((q >> 12) & 0xFu) - mm1) * C.y;
            acc += (ds0 * (float)((q >> 16) & 0xFu) - mm0) * A.z;
            acc += (ds1 * (float)((q >> 20) & 0xFu) - mm1) * C.z;
            acc += (ds0 * (float)((q >> 24) & 0xFu) - mm0) * A.w;
            acc += (ds1 * (float)(q >> 28) - mm1) * C.w;
        }
        for (int k = 16; k > 0; k >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k);
        if (lane == 0)
            y[row] = acc;
    }
}

/* RMSNorm (shared) + fused gate/up Q4_K GEMV + SwiGLU epilogue. */
__global__ void q4k_gate_silu_norm(const uint8_t *Wg, const uint8_t *Wu,
                                   float *h, int N, const float *x,
                                   const float *gamma, int K, float eps)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    int tid = threadIdx.x;
    int lane_t = tid & 31, wid = tid >> 5;
    const float4 *x4 = (const float4 *)x;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)xs;
    int n4 = K >> 2;
    int bd = (int)blockDim.x;
    float ss = 0.0f;
    if (n4 <= 4 * bd) {
        float4 w0, w1, w2, w3;
        int h0 = tid < n4, h1 = tid + bd < n4;
        int h2 = tid + 2 * bd < n4, h3 = tid + 3 * bd < n4;
        if (h0) { w0 = x4[tid]; ss += w0.x*w0.x + w0.y*w0.y + w0.z*w0.z + w0.w*w0.w; }
        if (h1) { w1 = x4[tid+bd]; ss += w1.x*w1.x + w1.y*w1.y + w1.z*w1.z + w1.w*w1.w; }
        if (h2) { w2 = x4[tid+2*bd]; ss += w2.x*w2.x + w2.y*w2.y + w2.z*w2.z + w2.w*w2.w; }
        if (h3) { w3 = x4[tid+3*bd]; ss += w3.x*w3.x + w3.y*w3.y + w3.z*w3.z + w3.w*w3.w; }
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane_t == 0) red[wid] = ss;
        __syncthreads();
        int nw_t = (bd + 31) >> 5;
        float tot = 0.0f;
        for (int w = 0; w < nw_t; w++) tot += red[w];
        float inv = rsqrtf(tot / (float)K + eps);
        if (h0) { int j=tid; float4 g=g4[j]; s4[j]=make_float4(w0.x*inv*g.x,w0.y*inv*g.y,w0.z*inv*g.z,w0.w*inv*g.w); }
        if (h1) { int j=tid+bd; float4 g=g4[j]; s4[j]=make_float4(w1.x*inv*g.x,w1.y*inv*g.y,w1.z*inv*g.z,w1.w*inv*g.w); }
        if (h2) { int j=tid+2*bd; float4 g=g4[j]; s4[j]=make_float4(w2.x*inv*g.x,w2.y*inv*g.y,w2.z*inv*g.z,w2.w*inv*g.w); }
        if (h3) { int j=tid+3*bd; float4 g=g4[j]; s4[j]=make_float4(w3.x*inv*g.x,w3.y*inv*g.y,w3.z*inv*g.z,w3.w*inv*g.w); }
    } else {
        for (int j = tid; j < n4; j += bd) {
            float4 w = x4[j];
            s4[j] = w;
            ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
        }
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane_t == 0) red[wid] = ss;
        __syncthreads();
        int nw_t = (bd + 31) >> 5;
        float tot = 0.0f;
        for (int w = 0; w < nw_t; w++) tot += red[w];
        float inv = rsqrtf(tot / (float)K + eps);
        for (int j = tid; j < n4; j += bd) {
            float4 w = s4[j];
            float4 g = g4[j];
            s4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                w.z * inv * g.z, w.w * inv * g.w);
        }
    }
    __syncthreads();

    int nb = K / 256;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + tid) >> 5; row < N; row += nw) {
        const uint8_t *pg = Wg + (size_t)row * nb * 144;
        const uint8_t *pu = Wu + (size_t)row * nb * 144;
        float ag = 0.0f, au = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const float *xb = xs + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            const uint8_t *bg = pg + b * 144;
            uint4 hg = *(const uint4 *)bg;
            float dg = qk_h2f((uint16_t)(hg.x & 0xffffu));
            float dming = qk_h2f((uint16_t)(hg.x >> 16));
            uint32_t qg = *(const uint32_t *)(bg + 16 + lane * 4);
            float sg0, mg0, sg1, mg1;
            q4k_scale_pair(hg.y, hg.z, hg.w, p, &sg0, &mg0, &sg1, &mg1);
            Q4K_ACC8(ag, qg, A, C, dg * sg0, dming * mg0, dg * sg1, dming * mg1);
            const uint8_t *bu = pu + b * 144;
            uint4 hu = *(const uint4 *)bu;
            float du = qk_h2f((uint16_t)(hu.x & 0xffffu));
            float dminu = qk_h2f((uint16_t)(hu.x >> 16));
            uint32_t qu = *(const uint32_t *)(bu + 16 + lane * 4);
            float su0, mu0, su1, mu1;
            q4k_scale_pair(hu.y, hu.z, hu.w, p, &su0, &mu0, &su1, &mu1);
            Q4K_ACC8(au, qu, A, C, du * su0, dminu * mu0, du * su1, dminu * mu1);
        }
        for (int k = 16; k > 0; k >>= 1) {
            ag += __shfl_down_sync(0xffffffffu, ag, k);
            au += __shfl_down_sync(0xffffffffu, au, k);
        }
        if (lane == 0) {
            float v = ag;
            float d = 1.0f + expf(-v);
            h[row] = (d == INFINITY ? v * 0.0f : v / d) * au;
        }
    }
}


/* Wide-load gate/up Q4_K GEMV with fused RMSNorm + SwiGLU. */
__global__ void q4k_gate_silu_norm_wide(const uint8_t *Wg, const uint8_t *Wu,
                                        float *h, int N, const float *x,
                                        const float *gamma, int K, float eps)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    int tid = threadIdx.x;
    int lane_t = tid & 31, wid = tid >> 5;
    const float4 *x4 = (const float4 *)x;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)xs;
    int n4 = K >> 2;
    int bd = (int)blockDim.x;
    float ss = 0.0f;
    if (n4 <= 4 * bd) {
        float4 w0, w1, w2, w3;
        int h0 = tid < n4, h1 = tid + bd < n4;
        int h2 = tid + 2 * bd < n4, h3 = tid + 3 * bd < n4;
        if (h0) { w0 = x4[tid]; ss += w0.x*w0.x + w0.y*w0.y + w0.z*w0.z + w0.w*w0.w; }
        if (h1) { w1 = x4[tid+bd]; ss += w1.x*w1.x + w1.y*w1.y + w1.z*w1.z + w1.w*w1.w; }
        if (h2) { w2 = x4[tid+2*bd]; ss += w2.x*w2.x + w2.y*w2.y + w2.z*w2.z + w2.w*w2.w; }
        if (h3) { w3 = x4[tid+3*bd]; ss += w3.x*w3.x + w3.y*w3.y + w3.z*w3.z + w3.w*w3.w; }
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane_t == 0) red[wid] = ss;
        __syncthreads();
        int nw_t = (bd + 31) >> 5;
        float tot = 0.0f;
        for (int w = 0; w < nw_t; w++) tot += red[w];
        float inv = rsqrtf(tot / (float)K + eps);
        if (h0) { int j = tid; float4 g = g4[j]; s4[j] = make_float4(w0.x*inv*g.x,w0.y*inv*g.y,w0.z*inv*g.z,w0.w*inv*g.w); }
        if (h1) { int j = tid+bd; float4 g = g4[j]; s4[j] = make_float4(w1.x*inv*g.x,w1.y*inv*g.y,w1.z*inv*g.z,w1.w*inv*g.w); }
        if (h2) { int j = tid+2*bd; float4 g = g4[j]; s4[j] = make_float4(w2.x*inv*g.x,w2.y*inv*g.y,w2.z*inv*g.z,w2.w*inv*g.w); }
        if (h3) { int j = tid+3*bd; float4 g = g4[j]; s4[j] = make_float4(w3.x*inv*g.x,w3.y*inv*g.y,w3.z*inv*g.z,w3.w*inv*g.w); }
    } else {
        for (int j = tid; j < n4; j += bd) {
            float4 w = x4[j];
            s4[j] = w;
            ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
        }
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane_t == 0) red[wid] = ss;
        __syncthreads();
        int nw_t = (bd + 31) >> 5;
        float tot = 0.0f;
        for (int w = 0; w < nw_t; w++) tot += red[w];
        float inv = rsqrtf(tot / (float)K + eps);
        for (int j = tid; j < n4; j += bd) {
            float4 w = s4[j], g = g4[j];
            s4[j] = make_float4(w.x*inv*g.x, w.y*inv*g.y, w.z*inv*g.z, w.w*inv*g.w);
        }
    }
    __syncthreads();

    int nb = K / 256;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int bl = lane >> 3;
    int j = lane & 7;
    int p = j >> 1;
    int hf = j & 1;
    for (int row = (blockIdx.x * blockDim.x + tid) >> 5; row < N; row += nw) {
        const uint8_t *pg = Wg + (size_t)row * nb * 144;
        const uint8_t *pu = Wu + (size_t)row * nb * 144;
        float ag = 0.0f, au = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
            int bb = b0 + bl;
            const uint8_t *bg = pg + (size_t)bb * 144;
            const uint8_t *bu = pu + (size_t)bb * 144;
            uint4 hg = *(const uint4 *)bg;
            uint4 hu = *(const uint4 *)bu;
            uint4 qg = *(const uint4 *)(bg + 16 + j * 16);
            uint4 qu = *(const uint4 *)(bu + 16 + j * 16);
            float dg = qk_h2f((uint16_t)(hg.x & 0xffffu));
            float dming = qk_h2f((uint16_t)(hg.x >> 16));
            float du = qk_h2f((uint16_t)(hu.x & 0xffffu));
            float dminu = qk_h2f((uint16_t)(hu.x >> 16));
            float sg0, mg0, sg1, mg1, su0, mu0, su1, mu1;
            q4k_scale_pair(hg.y, hg.z, hg.w, p, &sg0, &mg0, &sg1, &mg1);
            q4k_scale_pair(hu.y, hu.z, hu.w, p, &su0, &mu0, &su1, &mu1);
            float dsg0 = dg * sg0, mmg0 = dming * mg0;
            float dsg1 = dg * sg1, mmg1 = dming * mg1;
            float dsu0 = du * su0, mmu0 = dminu * mu0;
            float dsu1 = du * su1, mmu1 = dminu * mu1;
            const float *xl = xs + (size_t)bb * 256 + 64 * p + 16 * hf;
            const float *xh = xl + 32;
#define Q4GW2(qx, qy, off) do { \
                const float *xp = xl + (off); \
                const float *yp = xh + (off); \
                float4 av = *(const float4 *)xp; \
                float4 cv = *(const float4 *)yp; \
                ag += (dsg0 * (float)((qx) & 0xFu) - mmg0) * av.x; \
                ag += (dsg1 * (float)(((qx) >> 4) & 0xFu) - mmg1) * cv.x; \
                ag += (dsg0 * (float)(((qx) >> 8) & 0xFu) - mmg0) * av.y; \
                ag += (dsg1 * (float)(((qx) >> 12) & 0xFu) - mmg1) * cv.y; \
                ag += (dsg0 * (float)(((qx) >> 16) & 0xFu) - mmg0) * av.z; \
                ag += (dsg1 * (float)(((qx) >> 20) & 0xFu) - mmg1) * cv.z; \
                ag += (dsg0 * (float)(((qx) >> 24) & 0xFu) - mmg0) * av.w; \
                ag += (dsg1 * (float)((qx) >> 28) - mmg1) * cv.w; \
                au += (dsu0 * (float)((qy) & 0xFu) - mmu0) * av.x; \
                au += (dsu1 * (float)(((qy) >> 4) & 0xFu) - mmu1) * cv.x; \
                au += (dsu0 * (float)(((qy) >> 8) & 0xFu) - mmu0) * av.y; \
                au += (dsu1 * (float)(((qy) >> 12) & 0xFu) - mmu1) * cv.y; \
                au += (dsu0 * (float)(((qy) >> 16) & 0xFu) - mmu0) * av.z; \
                au += (dsu1 * (float)(((qy) >> 20) & 0xFu) - mmu1) * cv.z; \
                au += (dsu0 * (float)(((qy) >> 24) & 0xFu) - mmu0) * av.w; \
                au += (dsu1 * (float)((qy) >> 28) - mmu1) * cv.w; \
            } while (0)
            Q4GW2(qg.x, qu.x, 0);
            Q4GW2(qg.y, qu.y, 4);
            Q4GW2(qg.z, qu.z, 8);
            Q4GW2(qg.w, qu.w, 12);
#undef Q4GW2
        }
        for (int k = 16; k > 0; k >>= 1) {
            ag += __shfl_down_sync(0xffffffffu, ag, k);
            au += __shfl_down_sync(0xffffffffu, au, k);
        }
        if (lane == 0) {
            float v = ag;
            float d = 1.0f + expf(-v);
            h[row] = (d == INFINITY ? v * 0.0f : v / d) * au;
        }
    }
}

/* Fused gate/up Q4_K GEMV with SwiGLU epilogue: one warp computes row r of
 * both matrices with a shared x load and writes h[r] = silu(gate)*up. */
__global__ void q4k_gate_silu(const uint8_t *Wg, const uint8_t *Wu, float *h,
                              int N, const float *x, int K)
{
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N;
         row += nw) {
        const uint8_t *pg = Wg + (size_t)row * nb * 144;
        const uint8_t *pu = Wu + (size_t)row * nb * 144;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xb = x + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            const uint8_t *bg = pg + b * 144;
            uint4 hg = *(const uint4 *)bg;
            float dg = qk_h2f((uint16_t)(hg.x & 0xffffu));
            float dming = qk_h2f((uint16_t)(hg.x >> 16));
            uint32_t qg = *(const uint32_t *)(bg + 16 + lane * 4);
            float sg0, mg0, sg1, mg1;
            q4k_scale_pair(hg.y, hg.z, hg.w, p, &sg0, &mg0, &sg1, &mg1);
            Q4K_ACC8(ag, qg, A, C, dg * sg0, dming * mg0, dg * sg1, dming * mg1);
            const uint8_t *bu = pu + b * 144;
            uint4 hu = *(const uint4 *)bu;
            float du = qk_h2f((uint16_t)(hu.x & 0xffffu));
            float dminu = qk_h2f((uint16_t)(hu.x >> 16));
            uint32_t qu = *(const uint32_t *)(bu + 16 + lane * 4);
            float su0, mu0, su1, mu1;
            q4k_scale_pair(hu.y, hu.z, hu.w, p, &su0, &mu0, &su1, &mu1);
            Q4K_ACC8(au, qu, A, C, du * su0, dminu * mu0, du * su1, dminu * mu1);
        }
        for (int k = 16; k > 0; k >>= 1) {
            ag += __shfl_down_sync(0xffffffffu, ag, k);
            au += __shfl_down_sync(0xffffffffu, au, k);
        }
        if (lane == 0) {
            float v = ag;
            float d = 1.0f + expf(-v);
            h[row] = (d == INFINITY ? v * 0.0f : v / d) * au;
        }
    }
}

__global__ void q4k_qkv_norm_rope16(const uint8_t *W0, float *y0, int N0,
                                  const uint8_t *W1, float *y1, int N1,
                                  const uint8_t *W2, float *y2, int N2,
                                  const float *x, const float *gamma,
                                  float *xn_out, int K, float eps,
                                  int pos0, float base, const float *ff,
                                  int hd)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    __shared__ float ctab[64], stab[64];
    int tid = threadIdx.x;
    int lane_t = tid & 31, wid = tid >> 5;
    const float4 *x4 = (const float4 *)x;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)xs;
    int n4 = K >> 2;
    float ss = 0.0f;
    for (int j = tid; j < n4; j += blockDim.x) {
        float4 w = x4[j];
        s4[j] = w;
        ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane_t == 0)
        red[wid] = ss;
    __syncthreads();
    int nw_t = (blockDim.x + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nw_t; w++)
        tot += red[w];
    float inv = rsqrtf(tot / (float)K + eps);
    for (int j = tid; j < n4; j += blockDim.x) {
        float4 w = s4[j];
        float4 g = g4[j];
        float4 v = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                               w.z * inv * g.z, w.w * inv * g.w);
        s4[j] = v;
        if (blockIdx.x == 0 && xn_out)
            ((float4 *)xn_out)[j] = v;
    }
    {
        int half_t = hd >> 1;
        if (half_t > 64) half_t = 64;
        if (tid < half_t) {
            float freq = powf(base, -(float)(2 * tid) / (float)hd);
            if (ff)
                freq /= ff[tid];
            float ang = (float)pos0 * freq;
            ctab[tid] = cosf(ang);
            stab[tid] = sinf(ang);
        }
    }
    __syncthreads();

    int nb = K / 256;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    int P0 = (N0 + 1) / 2, P1 = (N1 + 1) / 2, P2 = (N2 + 1) / 2;
    int total = P0 + P1 + P2;
    int half = hd >> 1;
    for (int u = (blockIdx.x * blockDim.x + tid) >> 5; u < total; u += nw) {
        const uint8_t *W; float *y; int n, r0, local;
        if (u < P0) { W = W0; y = y0; n = N0; local = u; r0 = u * 2; }
        else if (u < P0 + P1) {
            W = W1; y = y1; n = N1; local = u - P0; r0 = local * 2;
        } else {
            W = W2; y = y2; n = N2; local = u - P0 - P1; r0 = local * 2;
        }
        int r1 = r0 + 1;
        int has2 = r1 < n;
        const uint8_t *p0 = W + (size_t)(r0 >> 4) * nb * 16 * 144;
        const uint8_t *p1 = has2 ? W + (size_t)(r1 >> 4) * nb * 16 * 144 : p0;
        const int ri0 = r0 & 15;
        const int ri1 = has2 ? (r1 & 15) : ri0;
        float a0 = 0.0f, a1 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xb = xs + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            const uint8_t *b0 = p0 + ((size_t)b * 16 + ri0) * 144;
            uint4 h0 = *(const uint4 *)b0;
            float d0 = qk_h2f((uint16_t)(h0.x & 0xffffu));
            float dm0 = qk_h2f((uint16_t)(h0.x >> 16));
            uint32_t q0 = *(const uint32_t *)(b0 + 16 + lane * 4);
            float s00, m00, s01, m01;
            q4k_scale_pair(h0.y, h0.z, h0.w, p, &s00, &m00, &s01, &m01);
            Q4K_ACC8(a0, q0, A, C, d0 * s00, dm0 * m00, d0 * s01, dm0 * m01);
            const uint8_t *b1 = p1 + ((size_t)b * 16 + ri1) * 144;
            uint4 h1 = *(const uint4 *)b1;
            float d1 = qk_h2f((uint16_t)(h1.x & 0xffffu));
            float dm1 = qk_h2f((uint16_t)(h1.x >> 16));
            uint32_t q1 = *(const uint32_t *)(b1 + 16 + lane * 4);
            float s10, m10, s11, m11;
            q4k_scale_pair(h1.y, h1.z, h1.w, p, &s10, &m10, &s11, &m11);
            Q4K_ACC8(a1, q1, A, C, d1 * s10, dm1 * m10, d1 * s11, dm1 * m11);
        }
        for (int k = 16; k > 0; k >>= 1) {
            a0 += __shfl_down_sync(0xffffffffu, a0, k);
            a1 += __shfl_down_sync(0xffffffffu, a1, k);
        }
        if (lane == 0) {
            if (u < P0 + P1 && has2) {
                int j = local % half;
                float c, s;
                if (half <= 64) {
                    c = ctab[j];
                    s = stab[j];
                } else {
                    float freq = powf(base, -(float)(2 * j) / (float)hd);
                    if (ff)
                        freq /= ff[j];
                    float ang = (float)pos0 * freq;
                    c = cosf(ang); s = sinf(ang);
                }
                y[r0] = a0 * c - a1 * s;
                y[r1] = a0 * s + a1 * c;
            } else {
                y[r0] = a0;
                if (has2)
                    y[r1] = a1;
            }
        }
    }
}

__global__ void q4k_gemv_res16(const uint8_t *W, const float *x, float *res,
                             int N, int K)
{
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N;
         row += nw) {
        const uint8_t *rowp = W + (size_t)(row >> 4) * nb * 16 * 144;
        const int ri = row & 15;
        float acc = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + ((size_t)b * 16 + ri) * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            float ds0 = d * s0, mm0 = dmin * m0;
            float ds1 = d * s1, mm1 = dmin * m1;
            const float *xb = x + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            acc += (ds0 * (float)(q & 0xFu) - mm0) * A.x;
            acc += (ds1 * (float)((q >> 4) & 0xFu) - mm1) * C.x;
            acc += (ds0 * (float)((q >> 8) & 0xFu) - mm0) * A.y;
            acc += (ds1 * (float)((q >> 12) & 0xFu) - mm1) * C.y;
            acc += (ds0 * (float)((q >> 16) & 0xFu) - mm0) * A.z;
            acc += (ds1 * (float)((q >> 20) & 0xFu) - mm1) * C.z;
            acc += (ds0 * (float)((q >> 24) & 0xFu) - mm0) * A.w;
            acc += (ds1 * (float)(q >> 28) - mm1) * C.w;
        }
        for (int k = 16; k > 0; k >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k);
        if (lane == 0)
            res[row] += acc;
    }
}

__global__ void q4k_gate_silu_norm16(const uint8_t *Wg, const uint8_t *Wu,
                                   float *h, int N, const float *x,
                                   const float *gamma, int K, float eps)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    int tid = threadIdx.x;
    int lane_t = tid & 31, wid = tid >> 5;
    const float4 *x4 = (const float4 *)x;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)xs;
    int n4 = K >> 2;
    float ss = 0.0f;
    for (int j = tid; j < n4; j += blockDim.x) {
        float4 w = x4[j];
        s4[j] = w;
        ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane_t == 0)
        red[wid] = ss;
    __syncthreads();
    int nw_t = (blockDim.x + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nw_t; w++)
        tot += red[w];
    float inv = rsqrtf(tot / (float)K + eps);
    for (int j = tid; j < n4; j += blockDim.x) {
        float4 w = s4[j];
        float4 g = g4[j];
        s4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                            w.z * inv * g.z, w.w * inv * g.w);
    }
    __syncthreads();

    int nb = K / 256;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + tid) >> 5; row < N; row += nw) {
        const uint8_t *pg = Wg + (size_t)(row >> 4) * nb * 16 * 144;
        const uint8_t *pu = Wu + (size_t)(row >> 4) * nb * 16 * 144;
        const int ri = row & 15;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xb = xs + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            const uint8_t *bg = pg + ((size_t)b * 16 + ri) * 144;
            uint4 hg = *(const uint4 *)bg;
            float dg = qk_h2f((uint16_t)(hg.x & 0xffffu));
            float dming = qk_h2f((uint16_t)(hg.x >> 16));
            uint32_t qg = *(const uint32_t *)(bg + 16 + lane * 4);
            float sg0, mg0, sg1, mg1;
            q4k_scale_pair(hg.y, hg.z, hg.w, p, &sg0, &mg0, &sg1, &mg1);
            Q4K_ACC8(ag, qg, A, C, dg * sg0, dming * mg0, dg * sg1, dming * mg1);
            const uint8_t *bu = pu + ((size_t)b * 16 + ri) * 144;
            uint4 hu = *(const uint4 *)bu;
            float du = qk_h2f((uint16_t)(hu.x & 0xffffu));
            float dminu = qk_h2f((uint16_t)(hu.x >> 16));
            uint32_t qu = *(const uint32_t *)(bu + 16 + lane * 4);
            float su0, mu0, su1, mu1;
            q4k_scale_pair(hu.y, hu.z, hu.w, p, &su0, &mu0, &su1, &mu1);
            Q4K_ACC8(au, qu, A, C, du * su0, dminu * mu0, du * su1, dminu * mu1);
        }
        for (int k = 16; k > 0; k >>= 1) {
            ag += __shfl_down_sync(0xffffffffu, ag, k);
            au += __shfl_down_sync(0xffffffffu, au, k);
        }
        if (lane == 0) {
            float v = ag;
            float d = 1.0f + expf(-v);
            h[row] = (d == INFINITY ? v * 0.0f : v / d) * au;
        }
    }
}


/* RMSNorm (single row, shared) + single-matrix Q4_K GEMV.  Block 0 stores
 * the normalized activation to xn_out so a following single-row GEMV can
 * reuse it.  Keeps one weight matrix per kernel for DRAM locality. */
__global__ void q4k_gemv_norm(const uint8_t *W, float *y, int N,
                              const float *x, const float *gamma,
                              float *xn_out, int K, float eps)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    int tid = threadIdx.x;
    int lane_t = tid & 31, wid = tid >> 5;
    const float4 *x4 = (const float4 *)x;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)xs;
    int n4 = K >> 2;
    float ss = 0.0f;
    for (int j = tid; j < n4; j += blockDim.x) {
        float4 w = x4[j];
        s4[j] = w;
        ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane_t == 0)
        red[wid] = ss;
    __syncthreads();
    int nw_t = (blockDim.x + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nw_t; w++)
        tot += red[w];
    float inv = rsqrtf(tot / (float)K + eps);
    for (int j = tid; j < n4; j += blockDim.x) {
        float4 w = s4[j];
        float4 g = g4[j];
        float4 v = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                               w.z * inv * g.z, w.w * inv * g.w);
        s4[j] = v;
        if (blockIdx.x == 0 && xn_out)
            ((float4 *)xn_out)[j] = v;
    }
    __syncthreads();

    int nb = K / 256;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + tid) >> 5; row < N; row += nw) {
        const uint8_t *rowp = W + (size_t)row * nb * 144;
        float acc = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + b * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            const float *xb = xs + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            Q4K_ACC8(acc, q, A, C, d * s0, dmin * m0, d * s1, dmin * m1);
        }
        for (int k = 16; k > 0; k >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k);
        if (lane == 0)
            y[row] = acc;
    }
}

/* Single-matrix Q4_K GEMV with SwiGLU epilogue: h[row] = silu(gate[row]) *
 * dot(W[row], x). */
__global__ void q4k_gemv_silu(const uint8_t *W, const float *gatef, float *h,
                              int N, const float *x, int K)
{
    __shared__ float xs[2048];
    int tid = threadIdx.x;
    for (int j = tid; j < K; j += blockDim.x)
        xs[j] = x[j];
    __syncthreads();
    int nb = K / 256;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + tid) >> 5; row < N; row += nw) {
        const uint8_t *rowp = W + (size_t)row * nb * 144;
        float acc = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + b * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            const float *xb = xs + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            Q4K_ACC8(acc, q, A, C, d * s0, dmin * m0, d * s1, dmin * m1);
        }
        for (int k = 16; k > 0; k >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k);
        if (lane == 0) {
            float v = gatef[row];
            float dd = 1.0f + expf(-v);
            h[row] = (dd == INFINITY ? v * 0.0f : v / dd) * acc;
        }
    }
}


__global__ void q4k_gemv_res_shx(const uint8_t *W, const float *x, float *res,
                             int N, int K)
{
    __shared__ float xs[8192];
    int tid = threadIdx.x;
    for (int j = tid; j < K; j += blockDim.x)
        xs[j] = x[j];
    __syncthreads();
    int nb = K / 256;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N;
         row += nw) {
        const uint8_t *rowp = W + (size_t)row * nb * 144;
        float acc = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + b * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            float ds0 = d * s0, mm0 = dmin * m0;
            float ds1 = d * s1, mm1 = dmin * m1;
            const float *xb = xs + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            acc += (ds0 * (float)(q & 0xFu) - mm0) * A.x;
            acc += (ds1 * (float)((q >> 4) & 0xFu) - mm1) * C.x;
            acc += (ds0 * (float)((q >> 8) & 0xFu) - mm0) * A.y;
            acc += (ds1 * (float)((q >> 12) & 0xFu) - mm1) * C.y;
            acc += (ds0 * (float)((q >> 16) & 0xFu) - mm0) * A.z;
            acc += (ds1 * (float)((q >> 20) & 0xFu) - mm1) * C.z;
            acc += (ds0 * (float)((q >> 24) & 0xFu) - mm0) * A.w;
            acc += (ds1 * (float)(q >> 28) - mm1) * C.w;
        }
        for (int k = 16; k > 0; k >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k);
        if (lane == 0)
            res[row] += acc;
    }
}


/* RMSNorm (shared) + sequential gate/up Q4_K GEMV + SwiGLU.  Each warp
 * streams its gate row completely, then its up row, so only one matrix is
 * in flight per warp and no gate/up intermediate buffers are touched. */
__global__ void q4k_gate_seq_norm(const uint8_t *Wg, const uint8_t *Wu,
                                  float *h, int N, const float *x,
                                  const float *gamma, int K, float eps)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    int tid = threadIdx.x;
    int lane_t = tid & 31, wid = tid >> 5;
    const float4 *x4 = (const float4 *)x;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)xs;
    int n4 = K >> 2;
    float ss = 0.0f;
    for (int j = tid; j < n4; j += blockDim.x) {
        float4 w = x4[j];
        s4[j] = w;
        ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane_t == 0)
        red[wid] = ss;
    __syncthreads();
    int nw_t = (blockDim.x + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nw_t; w++)
        tot += red[w];
    float inv = rsqrtf(tot / (float)K + eps);
    for (int j = tid; j < n4; j += blockDim.x) {
        float4 w = s4[j];
        float4 g = g4[j];
        s4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                            w.z * inv * g.z, w.w * inv * g.w);
    }
    __syncthreads();

    int nb = K / 256;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + tid) >> 5; row < N; row += nw) {
        const uint8_t *pg = Wg + (size_t)row * nb * 144;
        float ag = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = pg + b * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            const float *xb = xs + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            Q4K_ACC8(ag, q, A, C, d * s0, dmin * m0, d * s1, dmin * m1);
        }
        for (int k = 16; k > 0; k >>= 1)
            ag += __shfl_down_sync(0xffffffffu, ag, k);
        const uint8_t *pu = Wu + (size_t)row * nb * 144;
        float au = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = pu + b * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            const float *xb = xs + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            Q4K_ACC8(au, q, A, C, d * s0, dmin * m0, d * s1, dmin * m1);
        }
        for (int k = 16; k > 0; k >>= 1)
            au += __shfl_down_sync(0xffffffffu, au, k);
        if (lane == 0) {
            float v = ag;
            float dd = 1.0f + expf(-v);
            h[row] = (dd == INFINITY ? v * 0.0f : v / dd) * au;
        }
    }
}


/* Sequential single-matrix gate then up Q4_K GEMV with SwiGLU, taking an
 * already-normalized activation from global memory (L1/L2 cached). */
__global__ void q4k_gate_seq(const uint8_t *Wg, const uint8_t *Wu, float *h,
                             int N, const float *x, int K)
{
    int nb = K / 256;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + tid) >> 5; row < N; row += nw) {
        const uint8_t *pg = Wg + (size_t)row * nb * 144;
        float ag = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = pg + b * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            const float *xb = x + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            Q4K_ACC8(ag, q, A, C, d * s0, dmin * m0, d * s1, dmin * m1);
        }
        for (int k = 16; k > 0; k >>= 1)
            ag += __shfl_down_sync(0xffffffffu, ag, k);
        const uint8_t *pu = Wu + (size_t)row * nb * 144;
        float au = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = pu + b * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            const float *xb = x + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            Q4K_ACC8(au, q, A, C, d * s0, dmin * m0, d * s1, dmin * m1);
        }
        for (int k = 16; k > 0; k >>= 1)
            au += __shfl_down_sync(0xffffffffu, au, k);
        if (lane == 0) {
            float v = ag;
            float dd = 1.0f + expf(-v);
            h[row] = (dd == INFINITY ? v * 0.0f : v / dd) * au;
        }
    }
}


/* Two-phase gate/up SwiGLU: phase 1 streams all gate rows assigned to the
 * warp (8 rows), keeping the gate scalars in registers; phase 2 streams
 * the matching up rows and writes h = silu(gate)*up.  Keeps each phase on a
 * single contiguous matrix instead of interleaving matrices. */
__global__ void q4k_gate_2phase(const uint8_t *Wg, const uint8_t *Wu,
                                float *gatef, float *h, int N,
                                const float *x, int K)
{
    int nb = K / 256;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + tid) >> 5; row < N; row += nw) {
        const uint8_t *pg = Wg + (size_t)row * nb * 144;
        float ag = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = pg + b * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            const float *xb = x + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            Q4K_ACC8(ag, q, A, C, d * s0, dmin * m0, d * s1, dmin * m1);
        }
        for (int k2 = 16; k2 > 0; k2 >>= 1)
            ag += __shfl_down_sync(0xffffffffu, ag, k2);
        if (lane == 0)
            gatef[row] = ag;
    }
    __syncthreads();
    for (int row = (blockIdx.x * blockDim.x + tid) >> 5; row < N; row += nw) {
        const uint8_t *pu = Wu + (size_t)row * nb * 144;
        float au = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = pu + b * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            const float *xb = x + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            Q4K_ACC8(au, q, A, C, d * s0, dmin * m0, d * s1, dmin * m1);
        }
        for (int k2 = 16; k2 > 0; k2 >>= 1)
            au += __shfl_down_sync(0xffffffffu, au, k2);
        if (lane == 0) {
            float v = gatef[row];
            float dd = 1.0f + expf(-v);
            h[row] = (dd == INFINITY ? v * 0.0f : v / dd) * au;
        }
    }
}


/* Raw single-matrix Q4_K GEMV with SwiGLU epilogue (global activation). */
__global__ void q4k_gemv_silu_g(const uint8_t *W, const float *gatef, float *h,
                                int N, const float *x, int K)
{
    int nb = K / 256;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    for (int row = (blockIdx.x * blockDim.x + tid) >> 5; row < N; row += nw) {
        const uint8_t *rowp = W + (size_t)row * nb * 144;
        float acc = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + b * 144;
            uint4 hd = *(const uint4 *)blk;
            float d = qk_h2f((uint16_t)(hd.x & 0xffffu));
            float dmin = qk_h2f((uint16_t)(hd.x >> 16));
            uint32_t q = *(const uint32_t *)(blk + 16 + lane * 4);
            float s0, m0, s1, m1;
            q4k_scale_pair(hd.y, hd.z, hd.w, p, &s0, &m0, &s1, &m1);
            const float *xb = x + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            Q4K_ACC8(acc, q, A, C, d * s0, dmin * m0, d * s1, dmin * m1);
        }
        for (int k = 16; k > 0; k >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k);
        if (lane == 0) {
            float v = gatef[row];
            float dd = 1.0f + expf(-v);
            h[row] = (dd == INFINITY ? v * 0.0f : v / dd) * acc;
        }
    }
}


__global__ void rope_prep(const float *ff, float *cs, int pos0, float base, int hd)
{
    int j = threadIdx.x;
    int half = hd >> 1;
    if (j >= half || j >= 64)
        return;
    float freq = powf(base, -(float)(2 * j) / (float)hd);
    if (ff)
        freq /= ff[j];
    float ang = (float)pos0 * freq;
    cs[j] = cosf(ang);
    cs[64 + j] = sinf(ang);
}

__global__ void q4k_qkv_norm_rope_cs(const uint8_t *W0, float *y0, int N0,
                                  const uint8_t *W1, float *y1, int N1,
                                  const uint8_t *W2, float *y2, int N2,
                                  const float *x, const float *gamma,
                                  float *xn_out, int K, float eps,
                                  int pos0, float base, const float *ff,
                                  int hd, const float *cs)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    int tid = threadIdx.x;
    int lane_t = tid & 31, wid = tid >> 5;
    const float4 *x4 = (const float4 *)x;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)xs;
    int n4 = K >> 2;
    float ss = 0.0f;
    for (int j = tid; j < n4; j += blockDim.x) {
        float4 w = x4[j];
        s4[j] = w;
        ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
    }
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane_t == 0)
        red[wid] = ss;
    __syncthreads();
    int nw_t = (blockDim.x + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nw_t; w++)
        tot += red[w];
    float inv = rsqrtf(tot / (float)K + eps);
    for (int j = tid; j < n4; j += blockDim.x) {
        float4 w = s4[j];
        float4 g = g4[j];
        float4 v = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                               w.z * inv * g.z, w.w * inv * g.w);
        s4[j] = v;
        if (blockIdx.x == 0 && xn_out)
            ((float4 *)xn_out)[j] = v;
    }
    __syncthreads();

    int nb = K / 256;
    int lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int p = lane >> 3, off = (lane & 7) * 4;
    int P0 = (N0 + 1) / 2, P1 = (N1 + 1) / 2, P2 = (N2 + 1) / 2;
    int total = P0 + P1 + P2;
    int half = hd >> 1;
    for (int u = (blockIdx.x * blockDim.x + tid) >> 5; u < total; u += nw) {
        const uint8_t *W; float *y; int n, r0, local;
        if (u < P0) { W = W0; y = y0; n = N0; local = u; r0 = u * 2; }
        else if (u < P0 + P1) {
            W = W1; y = y1; n = N1; local = u - P0; r0 = local * 2;
        } else {
            W = W2; y = y2; n = N2; local = u - P0 - P1; r0 = local * 2;
        }
        int r1 = r0 + 1;
        int has2 = r1 < n;
        const uint8_t *p0 = W + (size_t)r0 * nb * 144;
        const uint8_t *p1 = has2 ? W + (size_t)r1 * nb * 144 : p0;
        float a0 = 0.0f, a1 = 0.0f;
        for (int b = 0; b < nb; b++) {
            const float *xb = xs + b * 256 + 64 * p + off;
            float4 A = *(const float4 *)xb;
            float4 C = *(const float4 *)(xb + 32);
            const uint8_t *b0 = p0 + b * 144;
            uint4 h0 = *(const uint4 *)b0;
            float d0 = qk_h2f((uint16_t)(h0.x & 0xffffu));
            float dm0 = qk_h2f((uint16_t)(h0.x >> 16));
            uint32_t q0 = *(const uint32_t *)(b0 + 16 + lane * 4);
            float s00, m00, s01, m01;
            q4k_scale_pair(h0.y, h0.z, h0.w, p, &s00, &m00, &s01, &m01);
            Q4K_ACC8(a0, q0, A, C, d0 * s00, dm0 * m00, d0 * s01, dm0 * m01);
            const uint8_t *b1 = p1 + b * 144;
            uint4 h1 = *(const uint4 *)b1;
            float d1 = qk_h2f((uint16_t)(h1.x & 0xffffu));
            float dm1 = qk_h2f((uint16_t)(h1.x >> 16));
            uint32_t q1 = *(const uint32_t *)(b1 + 16 + lane * 4);
            float s10, m10, s11, m11;
            q4k_scale_pair(h1.y, h1.z, h1.w, p, &s10, &m10, &s11, &m11);
            Q4K_ACC8(a1, q1, A, C, d1 * s10, dm1 * m10, d1 * s11, dm1 * m11);
        }
        for (int k = 16; k > 0; k >>= 1) {
            a0 += __shfl_down_sync(0xffffffffu, a0, k);
            a1 += __shfl_down_sync(0xffffffffu, a1, k);
        }
        if (lane == 0) {
            if (u < P0 + P1 && has2) {
                int j = local % half;
                float c = cs[j];
                float s = cs[64 + j];
                y[r0] = a0 * c - a1 * s;
                y[r1] = a0 * s + a1 * c;
            } else {
                y[r0] = a0;
                if (has2)
                    y[r1] = a1;
            }
        }
    }
}

#undef Q4K_ACC8


#endif /* KUDACC_AMDGPU */
#endif /* !KUDACC_QC */

#ifdef KUDACC_QC
/* read a 32-bit weight word at a BYTE offset: W is a uint8_t* SSBO, which
 * the codegen lowers as a byte buffer (index scales by sizeof(pointee)),
 * so the .comp's word offsets must be passed as byte offsets (word*4). */
__device__ static inline uint32_t qk_w32(const uint8_t *p, uint32_t bo)
{
    return *(const uint32_t *)(p + bo);
}
/* Workgroup-cooperative Q4_K GEMV: a transcription of the generate.c
 * q4k_gemv.comp digit-table algorithm.  Each 64-thread slice owns 4 rows:
 * 2 warps split the super-blocks (seg), the 32 lanes build a shared table
 * of d*scale / dmin*scale pairs once per 2-block chunk, then every lane
 * dots its quant word against x and reads the scales from the table; a
 * shared-memory tree reduces the 32 lane partials per row.  blockDim may
 * be any multiple of 64 (slices are independent); the q8b_rows_per_group
 * pragma lets the loader size the grid to one pass over the rows.  The
 * per-lane FP op order matches the .comp exactly (no FMA contraction), so
 * greedy decode ids are bit-identical to the generate.c image. */
// q8b_rows_per_group 4 N
__global__ void __launch_bounds__(64) q4k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    __shared__ float red[256];    /* tbl[0..256) + reduction, one 64-thread slice */
    uint32_t li = threadIdx.x;
    uint32_t lane = li & 31u;
    uint32_t grp = li >> 5;
    uint32_t seg = grp & 1u;
    uint32_t slice = li >> 6;
    uint32_t S = blockDim.x >> 6;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t groups = gridDim.x;
    uint32_t m = lane >> 3;
    uint32_t xbase = m * 64u + (lane & 7u) * 4u;
    uint32_t n = (uint32_t)N;
    uint32_t last = n - 1u;
    uint32_t nch = ((unb + 1u) / 2u + 1u) / 2u;
    uint32_t tbase = grp * 128u;
    uint32_t tm = lane & 3u;
    uint32_t sha = (tm & 1u) * 16u;
    uint32_t hi = tm >= 2u;
    uint32_t smask = hi ? 15u : 63u;
    uint32_t hmask = hi ? 48u : 0u;
    uint32_t tbl_l = (lane >> 2) & 1u;
    uint32_t trl = lane >> 3;
    for (uint32_t base = blockIdx.x * (S * 4u); base < n;
         base += groups * (S * 4u)) {
        uint32_t rb = base + slice * 4u + (grp >> 1) * 4u;
        uint32_t b0 = seg * unb / 2u;
        uint32_t b1 = (seg + 1u) * unb / 2u;
        uint32_t o0 = (rb + 0u < last ? rb + 0u : last) * unb * 36u;
        float a0 = 0.0f;
        uint32_t o1 = (rb + 1u < last ? rb + 1u : last) * unb * 36u;
        float a1 = 0.0f;
        uint32_t o2 = (rb + 2u < last ? rb + 2u : last) * unb * 36u;
        float a2 = 0.0f;
        uint32_t o3 = (rb + 3u < last ? rb + 3u : last) * unb * 36u;
        float a3 = 0.0f;
        uint32_t pt0 = (rb + trl < last ? rb + trl : last) * unb * 36u;
        uint32_t xo = xbase + b0 * 256u;
        uint32_t bo = b0 * 36u;
        for (uint32_t ch = 0u; ch < nch; ch++) {
            uint32_t cb = b0 + ch * 2u;
            uint32_t tblk = (cb + tbl_l < unb ? cb + tbl_l : unb - 1u) * 36u;
            {
                uint32_t p = (pt0 + tblk) * 4u;
                uint32_t h0 = qk_w32(W, p), h1 = qk_w32(W, p + 4u), h2 = qk_w32(W, p + 8u), h3 = qk_w32(W, p + 12u);
                uint32_t ca = h1 >> sha, cb2 = h2 >> sha, cc = h3 >> sha;
                uint32_t xs = hi ? cc : ca;
                uint32_t xn = hi ? cc >> 4 : cb2;
                uint32_t s0 = (xs & smask) | ((ca >> 2) & hmask);
                uint32_t n0 = (xn & smask) | ((cb2 >> 2) & hmask);
                uint32_t s1 = ((xs >> 8) & smask) | ((ca >> 10) & hmask);
                uint32_t n1 = ((xn >> 8) & smask) | ((cb2 >> 10) & hmask);
                float d = qk_h2f((uint16_t)(h0 & 65535u));
                float dmin = qk_h2f((uint16_t)(h0 >> 16));
                uint32_t tq = tbase + lane * 4u;
                red[tq] = d * (float)(int)s0; red[tq + 1u] = d * (float)(int)s1;
                red[tq + 2u] = dmin * (float)(int)n0; red[tq + 3u] = dmin * (float)(int)n1;
            }
            __syncthreads();
            uint32_t cend = cb + 2u < b1 ? cb + 2u : b1;
            uint32_t tp = tbase + m * 4u;
            for (uint32_t b = cb; b < cend; b++) {
                float xl0 = x[xo + 0u], xl1 = x[xo + 1u];
                float xl2 = x[xo + 2u], xl3 = x[xo + 3u];
                float xh0 = x[xo + 32u], xh1 = x[xo + 33u];
                float xh2 = x[xo + 34u], xh3 = x[xo + 35u];
                float sxl = ((xl0 + xl1) + (xl2 + xl3));
                float sxh = ((xh0 + xh1) + (xh2 + xh3));
                {
                    uint32_t q = qk_w32(W, (o0 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 0u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a0 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                }
                {
                    uint32_t q = qk_w32(W, (o1 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 32u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a1 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                }
                {
                    uint32_t q = qk_w32(W, (o2 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 64u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a2 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                }
                {
                    uint32_t q = qk_w32(W, (o3 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 96u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a3 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                }
                xo += 256u; bo += 36u; tp += 16u;
            }
            __syncthreads();
        }
        red[li * 4u + 0u] = a0;
        red[li * 4u + 1u] = a1;
        red[li * 4u + 2u] = a2;
        red[li * 4u + 3u] = a3;
        __syncthreads();
        uint32_t pr = lane & 3u;
        uint32_t pb = (li - pr) * 4u + pr;
        float ps = ((red[pb + 0u] + red[pb + 4u]) + (red[pb + 8u] + red[pb + 12u]));
        red[li * 4u + pr] = ps;
        __syncthreads();
        if (lane < 4u) {
            uint32_t sb = li * 4u + lane;
            float pg = (((red[sb + 0u] + red[sb + 16u]) + (red[sb + 32u] + red[sb + 48u])) + ((red[sb + 64u] + red[sb + 80u]) + (red[sb + 96u] + red[sb + 112u])));
            red[sb] = pg;
        }
        __syncthreads();
        if (seg == 0u && lane < 4u) {
            uint32_t row = rb + lane;
            if (row < n) {
                uint32_t sb = li * 4u + lane;
                y[row] = (red[sb + 0u] + red[sb + 128u]);
            }
        }
        __syncthreads();
    }
}

/* R8S1 Q4_K GEMV (q4k_gemvr8s1.comp): one 64-thread workgroup owns 16 rows
 * (2 warps x 8 rows), no super-block split — each warp walks the whole K
 * range, so large-N short-K launches (lm_head / vocab chunks) halve the
 * table traffic per row versus the R4S2 form.  Transcription of the .comp
 * digit-table algorithm; per-lane FP op order matches exactly (no FMA
 * contraction), so greedy decode ids stay bit-identical. */
// q8b_rows_per_group 16 N
__global__ void __launch_bounds__(64) q4k_gemvr8s1(const uint8_t *W, const float *x, float *y,
                             int N, int K)
{
    __shared__ float red[512];    /* tbl[0..512) + reduction, two 32-lane warps */
    uint32_t li = threadIdx.x;
    uint32_t lane = li & 31u;
    uint32_t grp = li >> 5;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t groups = gridDim.x;
    uint32_t m = lane >> 3;
    uint32_t xbase = m * 64u + (lane & 7u) * 4u;
    uint32_t n = (uint32_t)N;
    uint32_t last = n - 1u;
    uint32_t nch = (unb + 1u) / 2u;
    uint32_t tbase = grp * 256u;
    uint32_t tm = lane & 3u;
    uint32_t sha = (tm & 1u) * 16u;
    uint32_t hi = tm >= 2u;
    uint32_t smask = hi ? 15u : 63u;
    uint32_t hmask = hi ? 48u : 0u;
    uint32_t tbl_l = (lane >> 2) & 1u;
    uint32_t trl = lane >> 3;
    for (uint32_t base = blockIdx.x * 16u; base < n;
         base += groups * 16u) {
        uint32_t rb = base + grp * 8u;
        uint32_t b0 = 0u;
        uint32_t b1 = unb;
        uint32_t o0 = (rb + 0u < last ? rb + 0u : last) * unb * 36u;
        float a0 = 0.0f;
        uint32_t o1 = (rb + 1u < last ? rb + 1u : last) * unb * 36u;
        float a1 = 0.0f;
        uint32_t o2 = (rb + 2u < last ? rb + 2u : last) * unb * 36u;
        float a2 = 0.0f;
        uint32_t o3 = (rb + 3u < last ? rb + 3u : last) * unb * 36u;
        float a3 = 0.0f;
        uint32_t o4 = (rb + 4u < last ? rb + 4u : last) * unb * 36u;
        float a4 = 0.0f;
        uint32_t o5 = (rb + 5u < last ? rb + 5u : last) * unb * 36u;
        float a5 = 0.0f;
        uint32_t o6 = (rb + 6u < last ? rb + 6u : last) * unb * 36u;
        float a6 = 0.0f;
        uint32_t o7 = (rb + 7u < last ? rb + 7u : last) * unb * 36u;
        float a7 = 0.0f;
        uint32_t pt0 = (rb + trl < last ? rb + trl : last) * unb * 36u;
        uint32_t pt1 = (rb + trl + 4u < last ? rb + trl + 4u : last) * unb * 36u;
        uint32_t xo = xbase + b0 * 256u;
        uint32_t bo = b0 * 36u;
        for (uint32_t ch = 0u; ch < nch; ch++) {
            uint32_t cb = b0 + ch * 2u;
            uint32_t tblk = (cb + tbl_l < unb ? cb + tbl_l : unb - 1u) * 36u;
            {
                uint32_t p = (pt0 + tblk) * 4u;
                uint32_t h0 = qk_w32(W, p), h1 = qk_w32(W, p + 4u), h2 = qk_w32(W, p + 8u), h3 = qk_w32(W, p + 12u);
                uint32_t ca = h1 >> sha, cb2 = h2 >> sha, cc = h3 >> sha;
                uint32_t xs = hi ? cc : ca;
                uint32_t xn = hi ? cc >> 4 : cb2;
                uint32_t s0 = (xs & smask) | ((ca >> 2) & hmask);
                uint32_t n0 = (xn & smask) | ((cb2 >> 2) & hmask);
                uint32_t s1 = ((xs >> 8) & smask) | ((ca >> 10) & hmask);
                uint32_t n1 = ((xn >> 8) & smask) | ((cb2 >> 10) & hmask);
                float d = qk_h2f((uint16_t)(h0 & 65535u));
                float dmin = qk_h2f((uint16_t)(h0 >> 16));
                uint32_t tq = tbase + lane * 4u;
                red[tq] = d * (float)(int)s0; red[tq + 1u] = d * (float)(int)s1;
                red[tq + 2u] = dmin * (float)(int)n0; red[tq + 3u] = dmin * (float)(int)n1;
            }
            {
                uint32_t p = (pt1 + tblk) * 4u;
                uint32_t h0 = qk_w32(W, p), h1 = qk_w32(W, p + 4u), h2 = qk_w32(W, p + 8u), h3 = qk_w32(W, p + 12u);
                uint32_t ca = h1 >> sha, cb2 = h2 >> sha, cc = h3 >> sha;
                uint32_t xs = hi ? cc : ca;
                uint32_t xn = hi ? cc >> 4 : cb2;
                uint32_t s0 = (xs & smask) | ((ca >> 2) & hmask);
                uint32_t n0 = (xn & smask) | ((cb2 >> 2) & hmask);
                uint32_t s1 = ((xs >> 8) & smask) | ((ca >> 10) & hmask);
                uint32_t n1 = ((xn >> 8) & smask) | ((cb2 >> 10) & hmask);
                float d = qk_h2f((uint16_t)(h0 & 65535u));
                float dmin = qk_h2f((uint16_t)(h0 >> 16));
                uint32_t tq = tbase + (lane + 32u) * 4u;
                red[tq] = d * (float)(int)s0; red[tq + 1u] = d * (float)(int)s1;
                red[tq + 2u] = dmin * (float)(int)n0; red[tq + 3u] = dmin * (float)(int)n1;
            }
            __syncthreads();
            uint32_t cend = (cb + 2u < b1 ? cb + 2u : b1);
            uint32_t tp = tbase + m * 4u;
            for (uint32_t b = cb; b < cend; b++) {
                float xl0 = x[xo + 0u], xl1 = x[xo + 1u];
                float xl2 = x[xo + 2u], xl3 = x[xo + 3u];
                float xh0 = x[xo + 32u], xh1 = x[xo + 33u];
                float xh2 = x[xo + 34u], xh3 = x[xo + 35u];
                float sxl = ((xl0 + xl1) + (xl2 + xl3));
                float sxh = ((xh0 + xh1) + (xh2 + xh3));
                {
                    uint32_t q = qk_w32(W, (o0 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 0u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a0 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                }
                {
                    uint32_t q = qk_w32(W, (o1 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 32u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a1 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                }
                {
                    uint32_t q = qk_w32(W, (o2 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 64u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a2 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                }
                {
                    uint32_t q = qk_w32(W, (o3 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 96u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a3 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                }
                {
                    uint32_t q = qk_w32(W, (o4 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 128u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a4 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                }
                {
                    uint32_t q = qk_w32(W, (o5 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 160u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a5 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                }
                {
                    uint32_t q = qk_w32(W, (o6 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 192u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a6 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                }
                {
                    uint32_t q = qk_w32(W, (o7 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 224u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a7 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                }
                xo += 256u; bo += 36u; tp += 16u;
            }
            __syncthreads();
        }
        red[li * 8u + 0u] = a0;
        red[li * 8u + 1u] = a1;
        red[li * 8u + 2u] = a2;
        red[li * 8u + 3u] = a3;
        red[li * 8u + 4u] = a4;
        red[li * 8u + 5u] = a5;
        red[li * 8u + 6u] = a6;
        red[li * 8u + 7u] = a7;
        __syncthreads();
        uint32_t pr = lane & 7u;
        uint32_t pb = (li - pr) * 8u + pr;
        float ps = (((red[pb + 0u] + red[pb + 8u]) + (red[pb + 16u] + red[pb + 24u])) + ((red[pb + 32u] + red[pb + 40u]) + (red[pb + 48u] + red[pb + 56u])));
        red[li * 8u + pr] = ps;
        __syncthreads();
        if (lane < 8u) {
            uint32_t row = rb + lane;
            if (row < n) {
                uint32_t sb = li * 8u + lane;
                y[row] = ((red[sb + 0u] + red[sb + 64u]) + (red[sb + 128u] + red[sb + 192u]));
            }
        }
        __syncthreads();
    }
}

/* Two-column Q4_K GEMV (q4k_gemv2.comp): x holds two K-float columns back
 * to back, y receives y[row] and y[n+row].  Same cooperative form as
 * q4k_gemv above with a second accumulator bank sharing each quant word;
 * the per-lane FP op order matches the .comp exactly (no FMA contraction),
 * so greedy decode ids stay bit-identical to the generate.c image. */
// q8b_rows_per_group 4 N
__global__ void __launch_bounds__(64) q4k_gemv2(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    __shared__ float red[1024];   /* red[0..512) + reduction banks, one slice */
    uint32_t li = threadIdx.x;
    uint32_t lane = li & 31u;
    uint32_t grp = li >> 5;
    uint32_t seg = grp & 1u;
    uint32_t slice = li >> 6;
    uint32_t S = blockDim.x >> 6;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t groups = gridDim.x;
    uint32_t m = lane >> 3;
    uint32_t xbase = m * 64u + (lane & 7u) * 4u;
    uint32_t n = (uint32_t)N;
    uint32_t last = n - 1u;
    uint32_t nch = ((unb + 1u) / 2u + 1u) / 2u;
    uint32_t tbase = grp * 128u;
    uint32_t tm = lane & 3u;
    uint32_t sha = (tm & 1u) * 16u;
    uint32_t hi = tm >= 2u;
    uint32_t smask = hi ? 15u : 63u;
    uint32_t hmask = hi ? 48u : 0u;
    uint32_t tbl_l = (lane >> 2) & 1u;
    uint32_t trl = lane >> 3;
    for (uint32_t base = blockIdx.x * (S * 4u); base < n;
         base += groups * (S * 4u)) {
        uint32_t rb = base + slice * 4u;
        uint32_t b0 = seg * unb / 2u;
        uint32_t b1 = (seg + 1u) * unb / 2u;
        uint32_t o0 = (rb + 0u < last ? rb + 0u : last) * unb * 36u;
        float a0 = 0.0f;
        float sa0 = 0.0f;
        uint32_t o1 = (rb + 1u < last ? rb + 1u : last) * unb * 36u;
        float a1 = 0.0f;
        float sa1 = 0.0f;
        uint32_t o2 = (rb + 2u < last ? rb + 2u : last) * unb * 36u;
        float a2 = 0.0f;
        float sa2 = 0.0f;
        uint32_t o3 = (rb + 3u < last ? rb + 3u : last) * unb * 36u;
        float a3 = 0.0f;
        float sa3 = 0.0f;
        uint32_t pt0 = (rb + trl < last ? rb + trl : last) * unb * 36u;
        uint32_t xo = xbase + b0 * 256u;
        uint32_t bo = b0 * 36u;
        for (uint32_t ch = 0u; ch < nch; ch++) {
            uint32_t cb = b0 + ch * 2u;
            uint32_t tblk = (cb + tbl_l < unb ? cb + tbl_l : unb - 1u) * 36u;
            {
                uint32_t p = (pt0 + tblk) * 4u;
                uint32_t h0 = qk_w32(W, p), h1 = qk_w32(W, p + 4u), h2 = qk_w32(W, p + 8u), h3 = qk_w32(W, p + 12u);
                uint32_t ca = h1 >> sha, cb2 = h2 >> sha, cc = h3 >> sha;
                uint32_t xs = hi ? cc : ca;
                uint32_t xn = hi ? cc >> 4 : cb2;
                uint32_t s0 = (xs & smask) | ((ca >> 2) & hmask);
                uint32_t n0 = (xn & smask) | ((cb2 >> 2) & hmask);
                uint32_t s1 = ((xs >> 8) & smask) | ((ca >> 10) & hmask);
                uint32_t n1 = ((xn >> 8) & smask) | ((cb2 >> 10) & hmask);
                float d = qk_h2f((uint16_t)(h0 & 65535u));
                float dmin = qk_h2f((uint16_t)(h0 >> 16));
                uint32_t tq = tbase + lane * 4u;
                red[tq] = d * (float)(int)s0; red[tq + 1u] = d * (float)(int)s1;
                red[tq + 2u] = dmin * (float)(int)n0; red[tq + 3u] = dmin * (float)(int)n1;
            }
            __syncthreads();
            uint32_t cend = cb + 2u < b1 ? cb + 2u : b1;
            uint32_t tp = tbase + m * 4u;
            for (uint32_t b = cb; b < cend; b++) {
                float xl0 = x[xo + 0u], xl1 = x[xo + 1u];
                float xl2 = x[xo + 2u], xl3 = x[xo + 3u];
                float xh0 = x[xo + 32u], xh1 = x[xo + 33u];
                float xh2 = x[xo + 34u], xh3 = x[xo + 35u];
                uint32_t xo2 = xo + unb * 256u;
                float yl0 = x[xo2 + 0u], yl1 = x[xo2 + 1u];
                float yl2 = x[xo2 + 2u], yl3 = x[xo2 + 3u];
                float yh0 = x[xo2 + 32u], yh1 = x[xo2 + 33u];
                float yh2 = x[xo2 + 34u], yh3 = x[xo2 + 35u];
                float syl = ((yl0 + yl1) + (yl2 + yl3));
                float syh = ((yh0 + yh1) + (yh2 + yh3));
                float sxl = ((xl0 + xl1) + (xl2 + xl3));
                float sxh = ((xh0 + xh1) + (xh2 + xh3));
                {
                    uint32_t q = qk_w32(W, (o0 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 0u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a0 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                    float u0 = (((float)(int)((q >> 0u) & 15u) * yl0 + (float)(int)((q >> 8u) & 15u) * yl1) + ((float)(int)((q >> 16u) & 15u) * yl2 + (float)(int)((q >> 24u) & 15u) * yl3));
                    float u1 = (((float)(int)((q >> 4u) & 15u) * yh0 + (float)(int)((q >> 12u) & 15u) * yh1) + ((float)(int)((q >> 20u) & 15u) * yh2 + (float)(int)((q >> 28u) & 15u) * yh3));
                    sa0 += (red[tq] * u0 + red[tq + 1u] * u1) -
                           (red[tq + 2u] * syl + red[tq + 3u] * syh);
                }
                {
                    uint32_t q = qk_w32(W, (o1 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 32u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a1 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                    float u0 = (((float)(int)((q >> 0u) & 15u) * yl0 + (float)(int)((q >> 8u) & 15u) * yl1) + ((float)(int)((q >> 16u) & 15u) * yl2 + (float)(int)((q >> 24u) & 15u) * yl3));
                    float u1 = (((float)(int)((q >> 4u) & 15u) * yh0 + (float)(int)((q >> 12u) & 15u) * yh1) + ((float)(int)((q >> 20u) & 15u) * yh2 + (float)(int)((q >> 28u) & 15u) * yh3));
                    sa1 += (red[tq] * u0 + red[tq + 1u] * u1) -
                           (red[tq + 2u] * syl + red[tq + 3u] * syh);
                }
                {
                    uint32_t q = qk_w32(W, (o2 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 64u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a2 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                    float u0 = (((float)(int)((q >> 0u) & 15u) * yl0 + (float)(int)((q >> 8u) & 15u) * yl1) + ((float)(int)((q >> 16u) & 15u) * yl2 + (float)(int)((q >> 24u) & 15u) * yl3));
                    float u1 = (((float)(int)((q >> 4u) & 15u) * yh0 + (float)(int)((q >> 12u) & 15u) * yh1) + ((float)(int)((q >> 20u) & 15u) * yh2 + (float)(int)((q >> 28u) & 15u) * yh3));
                    sa2 += (red[tq] * u0 + red[tq + 1u] * u1) -
                           (red[tq + 2u] * syl + red[tq + 3u] * syh);
                }
                {
                    uint32_t q = qk_w32(W, (o3 + bo + 4u + lane) * 4u);
                    uint32_t tq = tp + 96u;
                    float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3));
                    float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3));
                    a3 += (red[tq] * t0 + red[tq + 1u] * t1) -
                          (red[tq + 2u] * sxl + red[tq + 3u] * sxh);
                    float u0 = (((float)(int)((q >> 0u) & 15u) * yl0 + (float)(int)((q >> 8u) & 15u) * yl1) + ((float)(int)((q >> 16u) & 15u) * yl2 + (float)(int)((q >> 24u) & 15u) * yl3));
                    float u1 = (((float)(int)((q >> 4u) & 15u) * yh0 + (float)(int)((q >> 12u) & 15u) * yh1) + ((float)(int)((q >> 20u) & 15u) * yh2 + (float)(int)((q >> 28u) & 15u) * yh3));
                    sa3 += (red[tq] * u0 + red[tq + 1u] * u1) -
                           (red[tq + 2u] * syl + red[tq + 3u] * syh);
                }
                xo += 256u; bo += 36u; tp += 16u;
            }
            __syncthreads();
        }
        red[li * 4u + 0u] = a0;
        red[li * 4u + 1u] = a1;
        red[li * 4u + 2u] = a2;
        red[li * 4u + 3u] = a3;
        red[512u + li * 4u + 0u] = sa0;
        red[512u + li * 4u + 1u] = sa1;
        red[512u + li * 4u + 2u] = sa2;
        red[512u + li * 4u + 3u] = sa3;
        __syncthreads();
        uint32_t pr = lane & 3u;
        uint32_t pb = (li - pr) * 4u + pr;
        float ps0 = ((red[pb + 0u] + red[pb + 4u]) + (red[pb + 8u] + red[pb + 12u]));
        red[li * 4u + pr] = ps0;
        float ps1 = ((red[512u + pb + 0u] + red[512u + pb + 4u]) + (red[512u + pb + 8u] + red[512u + pb + 12u]));
        red[512u + li * 4u + pr] = ps1;
        __syncthreads();
        if (lane < 4u) {
            uint32_t sb = li * 4u + lane;
            float pg0 = ((red[sb + 0u] + red[sb + 16u]) + (red[sb + 32u] + red[sb + 48u]));
            red[sb] = pg0;
            float pg1 = ((red[512u + sb + 0u] + red[512u + sb + 16u]) + (red[512u + sb + 32u] + red[512u + sb + 48u]));
            red[512u + sb] = pg1;
        }
        __syncthreads();
        if (seg == 0u && lane < 4u) {
            uint32_t row = rb + lane;
            if (row < n) {
                uint32_t sb = li * 4u + lane;
                y[row] = (red[sb + 0u] + red[sb + 128u]);
                y[n + row] = (red[512u + sb + 0u] + red[512u + sb + 128u]);
            }
        }
        __syncthreads();
    }
}

/* Three-column Q4_K GEMV (q4k_gemvc3.comp): x holds three K-float columns
 * back to back, y receives y[row], y[n+row] and y[2*n+row].  One 64-thread
 * workgroup owns 8 rows (2 warps split the super-blocks); the digit table
 * covers all 8 rows per 2-block chunk and three accumulator banks share
 * each quant word.  The per-lane FP op order matches the .comp exactly
 * (no FMA contraction), so greedy ids stay bit-identical. */
#define Q4K_C3_ROW(O, A, SA, S2A, TOFF)                                       \
    {                                                                         \
        uint32_t q = qk_w32(W, (O + bo + 4u + lane) * 4u);                    \
        uint32_t tq = tp + (TOFF);                                            \
        float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
        float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
        A += (red[tq] * t0 + red[tq + 1u] * t1) -                             \
             (red[tq + 2u] * sxl + red[tq + 3u] * sxh);                       \
        float u0 = (((float)(int)((q >> 0u) & 15u) * yl0 + (float)(int)((q >> 8u) & 15u) * yl1) + ((float)(int)((q >> 16u) & 15u) * yl2 + (float)(int)((q >> 24u) & 15u) * yl3)); \
        float u1 = (((float)(int)((q >> 4u) & 15u) * yh0 + (float)(int)((q >> 12u) & 15u) * yh1) + ((float)(int)((q >> 20u) & 15u) * yh2 + (float)(int)((q >> 28u) & 15u) * yh3)); \
        SA += (red[tq] * u0 + red[tq + 1u] * u1) -                            \
              (red[tq + 2u] * syl + red[tq + 3u] * syh);                      \
        float v20 = (((float)(int)((q >> 0u) & 15u) * y2l0 + (float)(int)((q >> 8u) & 15u) * y2l1) + ((float)(int)((q >> 16u) & 15u) * y2l2 + (float)(int)((q >> 24u) & 15u) * y2l3)); \
        float v21 = (((float)(int)((q >> 4u) & 15u) * y2h0 + (float)(int)((q >> 12u) & 15u) * y2h1) + ((float)(int)((q >> 20u) & 15u) * y2h2 + (float)(int)((q >> 28u) & 15u) * y2h3)); \
        S2A += (red[tq] * v20 + red[tq + 1u] * v21) -                         \
               (red[tq + 2u] * s2l + red[tq + 3u] * s2h);                     \
    }

// q8b_rows_per_group 8 N
__global__ void __launch_bounds__(64) q4k_gemvc3(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    __shared__ float red[1536];   /* tbl[0..512) + 3 reduction banks, one slice */
    uint32_t li = threadIdx.x;
    uint32_t lane = li & 31u;
    uint32_t grp = li >> 5;
    uint32_t seg = grp & 1u;
    uint32_t slice = li >> 6;
    uint32_t S = blockDim.x >> 6;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t groups = gridDim.x;
    uint32_t m = lane >> 3;
    uint32_t xbase = m * 64u + (lane & 7u) * 4u;
    uint32_t n = (uint32_t)N;
    uint32_t last = n - 1u;
    uint32_t nch = ((unb + 1u) / 2u + 1u) / 2u;
    uint32_t tbase = grp * 256u;
    uint32_t tm = lane & 3u;
    uint32_t sha = (tm & 1u) * 16u;
    uint32_t hi = tm >= 2u;
    uint32_t smask = hi ? 15u : 63u;
    uint32_t hmask = hi ? 48u : 0u;
    uint32_t tbl_l = (lane >> 2) & 1u;
    uint32_t trl = lane >> 3;
    for (uint32_t base = blockIdx.x * (S * 8u); base < n;
         base += groups * (S * 8u)) {
        uint32_t rb = base + slice * 8u + (grp >> 1) * 8u;
        uint32_t b0 = seg * unb / 2u;
        uint32_t b1 = (seg + 1u) * unb / 2u;
        uint32_t o0 = (rb + 0u < last ? rb + 0u : last) * unb * 36u;
        float a0 = 0.0f, sa0 = 0.0f, s2a0 = 0.0f;
        uint32_t o1 = (rb + 1u < last ? rb + 1u : last) * unb * 36u;
        float a1 = 0.0f, sa1 = 0.0f, s2a1 = 0.0f;
        uint32_t o2 = (rb + 2u < last ? rb + 2u : last) * unb * 36u;
        float a2 = 0.0f, sa2 = 0.0f, s2a2 = 0.0f;
        uint32_t o3 = (rb + 3u < last ? rb + 3u : last) * unb * 36u;
        float a3 = 0.0f, sa3 = 0.0f, s2a3 = 0.0f;
        uint32_t o4 = (rb + 4u < last ? rb + 4u : last) * unb * 36u;
        float a4 = 0.0f, sa4 = 0.0f, s2a4 = 0.0f;
        uint32_t o5 = (rb + 5u < last ? rb + 5u : last) * unb * 36u;
        float a5 = 0.0f, sa5 = 0.0f, s2a5 = 0.0f;
        uint32_t o6 = (rb + 6u < last ? rb + 6u : last) * unb * 36u;
        float a6 = 0.0f, sa6 = 0.0f, s2a6 = 0.0f;
        uint32_t o7 = (rb + 7u < last ? rb + 7u : last) * unb * 36u;
        float a7 = 0.0f, sa7 = 0.0f, s2a7 = 0.0f;
        uint32_t pt0 = (rb + trl < last ? rb + trl : last) * unb * 36u;
        uint32_t pt1 = (rb + trl + 4u < last ? rb + trl + 4u : last) * unb * 36u;
        uint32_t xo = xbase + b0 * 256u;
        uint32_t bo = b0 * 36u;
        for (uint32_t ch = 0u; ch < nch; ch++) {
            uint32_t cb = b0 + ch * 2u;
            uint32_t tblk = (cb + tbl_l < unb ? cb + tbl_l : unb - 1u) * 36u;
            {
                uint32_t p = (pt0 + tblk) * 4u;
                uint32_t h0 = qk_w32(W, p), h1 = qk_w32(W, p + 4u), h2 = qk_w32(W, p + 8u), h3 = qk_w32(W, p + 12u);
                uint32_t ca = h1 >> sha, cb2 = h2 >> sha, cc = h3 >> sha;
                uint32_t xs = hi ? cc : ca;
                uint32_t xn = hi ? cc >> 4 : cb2;
                uint32_t s0 = (xs & smask) | ((ca >> 2) & hmask);
                uint32_t n0 = (xn & smask) | ((cb2 >> 2) & hmask);
                uint32_t s1 = ((xs >> 8) & smask) | ((ca >> 10) & hmask);
                uint32_t n1 = ((xn >> 8) & smask) | ((cb2 >> 10) & hmask);
                float d = qk_h2f((uint16_t)(h0 & 65535u));
                float dmin = qk_h2f((uint16_t)(h0 >> 16));
                uint32_t tq = tbase + lane * 4u;
                red[tq] = d * (float)(int)s0; red[tq + 1u] = d * (float)(int)s1;
                red[tq + 2u] = dmin * (float)(int)n0; red[tq + 3u] = dmin * (float)(int)n1;
            }
            {
                uint32_t p = (pt1 + tblk) * 4u;
                uint32_t h0 = qk_w32(W, p), h1 = qk_w32(W, p + 4u), h2 = qk_w32(W, p + 8u), h3 = qk_w32(W, p + 12u);
                uint32_t ca = h1 >> sha, cb2 = h2 >> sha, cc = h3 >> sha;
                uint32_t xs = hi ? cc : ca;
                uint32_t xn = hi ? cc >> 4 : cb2;
                uint32_t s0 = (xs & smask) | ((ca >> 2) & hmask);
                uint32_t n0 = (xn & smask) | ((cb2 >> 2) & hmask);
                uint32_t s1 = ((xs >> 8) & smask) | ((ca >> 10) & hmask);
                uint32_t n1 = ((xn >> 8) & smask) | ((cb2 >> 10) & hmask);
                float d = qk_h2f((uint16_t)(h0 & 65535u));
                float dmin = qk_h2f((uint16_t)(h0 >> 16));
                uint32_t tq = tbase + (lane + 32u) * 4u;
                red[tq] = d * (float)(int)s0; red[tq + 1u] = d * (float)(int)s1;
                red[tq + 2u] = dmin * (float)(int)n0; red[tq + 3u] = dmin * (float)(int)n1;
            }
            __syncthreads();
            uint32_t cend = cb + 2u < b1 ? cb + 2u : b1;
            uint32_t tp = tbase + m * 4u;
            for (uint32_t b = cb; b < cend; b++) {
                float xl0 = x[xo + 0u], xl1 = x[xo + 1u];
                float xl2 = x[xo + 2u], xl3 = x[xo + 3u];
                float xh0 = x[xo + 32u], xh1 = x[xo + 33u];
                float xh2 = x[xo + 34u], xh3 = x[xo + 35u];
                uint32_t xo2 = xo + unb * 256u;
                float yl0 = x[xo2 + 0u], yl1 = x[xo2 + 1u];
                float yl2 = x[xo2 + 2u], yl3 = x[xo2 + 3u];
                float yh0 = x[xo2 + 32u], yh1 = x[xo2 + 33u];
                float yh2 = x[xo2 + 34u], yh3 = x[xo2 + 35u];
                float syl = ((yl0 + yl1) + (yl2 + yl3));
                float syh = ((yh0 + yh1) + (yh2 + yh3));
                uint32_t xo3 = xo + 2u * unb * 256u;
                float y2l0 = x[xo3 + 0u], y2l1 = x[xo3 + 1u];
                float y2l2 = x[xo3 + 2u], y2l3 = x[xo3 + 3u];
                float y2h0 = x[xo3 + 32u], y2h1 = x[xo3 + 33u];
                float y2h2 = x[xo3 + 34u], y2h3 = x[xo3 + 35u];
                float s2l = ((y2l0 + y2l1) + (y2l2 + y2l3));
                float s2h = ((y2h0 + y2h1) + (y2h2 + y2h3));
                float sxl = ((xl0 + xl1) + (xl2 + xl3));
                float sxh = ((xh0 + xh1) + (xh2 + xh3));
                Q4K_C3_ROW(o0, a0, sa0, s2a0, 0u)
                Q4K_C3_ROW(o1, a1, sa1, s2a1, 32u)
                Q4K_C3_ROW(o2, a2, sa2, s2a2, 64u)
                Q4K_C3_ROW(o3, a3, sa3, s2a3, 96u)
                Q4K_C3_ROW(o4, a4, sa4, s2a4, 128u)
                Q4K_C3_ROW(o5, a5, sa5, s2a5, 160u)
                Q4K_C3_ROW(o6, a6, sa6, s2a6, 192u)
                Q4K_C3_ROW(o7, a7, sa7, s2a7, 224u)
                xo += 256u; bo += 36u; tp += 16u;
            }
            __syncthreads();
        }
        red[li * 8u + 0u] = a0;
        red[li * 8u + 1u] = a1;
        red[li * 8u + 2u] = a2;
        red[li * 8u + 3u] = a3;
        red[li * 8u + 4u] = a4;
        red[li * 8u + 5u] = a5;
        red[li * 8u + 6u] = a6;
        red[li * 8u + 7u] = a7;
        red[512u + li * 8u + 0u] = sa0;
        red[512u + li * 8u + 1u] = sa1;
        red[512u + li * 8u + 2u] = sa2;
        red[512u + li * 8u + 3u] = sa3;
        red[512u + li * 8u + 4u] = sa4;
        red[512u + li * 8u + 5u] = sa5;
        red[512u + li * 8u + 6u] = sa6;
        red[512u + li * 8u + 7u] = sa7;
        red[1024u + li * 8u + 0u] = s2a0;
        red[1024u + li * 8u + 1u] = s2a1;
        red[1024u + li * 8u + 2u] = s2a2;
        red[1024u + li * 8u + 3u] = s2a3;
        red[1024u + li * 8u + 4u] = s2a4;
        red[1024u + li * 8u + 5u] = s2a5;
        red[1024u + li * 8u + 6u] = s2a6;
        red[1024u + li * 8u + 7u] = s2a7;
        __syncthreads();
        uint32_t pr = lane & 7u;
        uint32_t pb = (li - pr) * 8u + pr;
        float ps0 = (((red[pb + 0u] + red[pb + 8u]) + (red[pb + 16u] + red[pb + 24u])) + ((red[pb + 32u] + red[pb + 40u]) + (red[pb + 48u] + red[pb + 56u])));
        red[li * 8u + pr] = ps0;
        float ps1 = (((red[512u + pb + 0u] + red[512u + pb + 8u]) + (red[512u + pb + 16u] + red[512u + pb + 24u])) + ((red[512u + pb + 32u] + red[512u + pb + 40u]) + (red[512u + pb + 48u] + red[512u + pb + 56u])));
        red[512u + li * 8u + pr] = ps1;
        float ps2 = (((red[1024u + pb + 0u] + red[1024u + pb + 8u]) + (red[1024u + pb + 16u] + red[1024u + pb + 24u])) + ((red[1024u + pb + 32u] + red[1024u + pb + 40u]) + (red[1024u + pb + 48u] + red[1024u + pb + 56u])));
        red[1024u + li * 8u + pr] = ps2;
        __syncthreads();
        if (lane < 8u) {
            uint32_t sb = li * 8u + lane;
            red[sb] = ((red[sb + 0u] + red[sb + 64u]) + (red[sb + 128u] + red[sb + 192u]));
            red[512u + sb] = ((red[512u + sb + 0u] + red[512u + sb + 64u]) + (red[512u + sb + 128u] + red[512u + sb + 192u]));
            red[1024u + sb] = ((red[1024u + sb + 0u] + red[1024u + sb + 64u]) + (red[1024u + sb + 128u] + red[1024u + sb + 192u]));
        }
        __syncthreads();
        if (seg == 0u && lane < 8u) {
            uint32_t row = rb + lane;
            if (row < n) {
                uint32_t sb = li * 8u + lane;
                y[row] = (red[sb + 0u] + red[sb + 256u]);
                y[n + row] = (red[512u + sb + 0u] + red[512u + sb + 256u]);
                y[2u * n + row] = (red[1024u + sb + 0u] + red[1024u + sb + 256u]);
            }
        }
        __syncthreads();
    }
}
#undef Q4K_C3_ROW

/* Three-matrix fused Q4_K GEMV (q4k_gemv3.comp): q/k/v (or gate/up/down)
 * against one x in a single launch.  One 64-thread workgroup owns 16 rows
 * of ONE matrix (2 warps x 8 rows, no super-block split); the workgroup id
 * picks the matrix, null weights contribute zero groups.  The digit table
 * and the per-lane FP op order match the .comp exactly.  The body is a
 * macro so all three branches keep the kernel-parameter pointer provenance
 * (the byte-offset SSBO model binds W0/W1/W2 directly). */
#define Q4K_GEMV3_BODY(W, Y, N, BASE)                                          \
    do {                                                                        \
        uint32_t n = (N);                                                       \
        uint32_t base = (BASE);                                                 \
        if (base < n) {                                                         \
            uint32_t last = n - 1u;                                             \
            uint32_t rb = base + grp * 8u;                                      \
            uint32_t o0 = (rb + 0u < last ? rb + 0u : last) * unb * 36u;        \
            float a0 = 0.0f;                                                    \
            uint32_t o1 = (rb + 1u < last ? rb + 1u : last) * unb * 36u;        \
            float a1 = 0.0f;                                                    \
            uint32_t o2 = (rb + 2u < last ? rb + 2u : last) * unb * 36u;        \
            float a2 = 0.0f;                                                    \
            uint32_t o3 = (rb + 3u < last ? rb + 3u : last) * unb * 36u;        \
            float a3 = 0.0f;                                                    \
            uint32_t o4 = (rb + 4u < last ? rb + 4u : last) * unb * 36u;        \
            float a4 = 0.0f;                                                    \
            uint32_t o5 = (rb + 5u < last ? rb + 5u : last) * unb * 36u;        \
            float a5 = 0.0f;                                                    \
            uint32_t o6 = (rb + 6u < last ? rb + 6u : last) * unb * 36u;        \
            float a6 = 0.0f;                                                    \
            uint32_t o7 = (rb + 7u < last ? rb + 7u : last) * unb * 36u;        \
            float a7 = 0.0f;                                                    \
            uint32_t pt0 = (rb + trl < last ? rb + trl : last) * unb * 36u;     \
            uint32_t pt1 = (rb + trl + 4u < last ? rb + trl + 4u : last) * unb * 36u; \
            uint32_t xo = xbase;                                                \
            uint32_t bo = 0u;                                                   \
            for (uint32_t ch = 0u; ch < nch; ch++) {                            \
                uint32_t cb = ch * 2u;                                          \
                uint32_t tblk = (cb + tbl_l < unb ? cb + tbl_l : unb - 1u) * 36u; \
                {                                                               \
                    uint32_t p = (pt0 + tblk) * 4u;                             \
                    uint32_t h0 = qk_w32(W, p), h1 = qk_w32(W, p + 4u), h2 = qk_w32(W, p + 8u), h3 = qk_w32(W, p + 12u); \
                    uint32_t ca = h1 >> sha, cb2 = h2 >> sha, cc = h3 >> sha;   \
                    uint32_t xs = hi ? cc : ca;                                 \
                    uint32_t xn = hi ? cc >> 4 : cb2;                           \
                    uint32_t s0 = (xs & smask) | ((ca >> 2) & hmask);           \
                    uint32_t n0 = (xn & smask) | ((cb2 >> 2) & hmask);          \
                    uint32_t s1 = ((xs >> 8) & smask) | ((ca >> 10) & hmask);   \
                    uint32_t n1 = ((xn >> 8) & smask) | ((cb2 >> 10) & hmask);  \
                    float d = qk_h2f((uint16_t)(h0 & 65535u));                  \
                    float dmin = qk_h2f((uint16_t)(h0 >> 16));                  \
                    uint32_t tq = tbase + lane * 4u;                            \
                    red[tq] = d * (float)(int)s0; red[tq + 1u] = d * (float)(int)s1; \
                    red[tq + 2u] = dmin * (float)(int)n0; red[tq + 3u] = dmin * (float)(int)n1; \
                }                                                               \
                {                                                               \
                    uint32_t p = (pt1 + tblk) * 4u;                             \
                    uint32_t h0 = qk_w32(W, p), h1 = qk_w32(W, p + 4u), h2 = qk_w32(W, p + 8u), h3 = qk_w32(W, p + 12u); \
                    uint32_t ca = h1 >> sha, cb2 = h2 >> sha, cc = h3 >> sha;   \
                    uint32_t xs = hi ? cc : ca;                                 \
                    uint32_t xn = hi ? cc >> 4 : cb2;                           \
                    uint32_t s0 = (xs & smask) | ((ca >> 2) & hmask);           \
                    uint32_t n0 = (xn & smask) | ((cb2 >> 2) & hmask);          \
                    uint32_t s1 = ((xs >> 8) & smask) | ((ca >> 10) & hmask);   \
                    uint32_t n1 = ((xn >> 8) & smask) | ((cb2 >> 10) & hmask);  \
                    float d = qk_h2f((uint16_t)(h0 & 65535u));                  \
                    float dmin = qk_h2f((uint16_t)(h0 >> 16));                  \
                    uint32_t tq = tbase + (lane + 32u) * 4u;                    \
                    red[tq] = d * (float)(int)s0; red[tq + 1u] = d * (float)(int)s1; \
                    red[tq + 2u] = dmin * (float)(int)n0; red[tq + 3u] = dmin * (float)(int)n1; \
                }                                                               \
                __syncthreads();                                                \
                uint32_t cend = cb + 2u < unb ? cb + 2u : unb;                  \
                uint32_t tp = tbase + m * 4u;                                   \
                for (uint32_t b = cb; b < cend; b++) {                          \
                    float xl0 = x[xo + 0u], xl1 = x[xo + 1u];                   \
                    float xl2 = x[xo + 2u], xl3 = x[xo + 3u];                   \
                    float xh0 = x[xo + 32u], xh1 = x[xo + 33u];                 \
                    float xh2 = x[xo + 34u], xh3 = x[xo + 35u];                 \
                    float sxl = ((xl0 + xl1) + (xl2 + xl3));                    \
                    float sxh = ((xh0 + xh1) + (xh2 + xh3));                    \
                    {                                                           \
                        uint32_t q = qk_w32(W, (o0 + bo + 4u + lane) * 4u);     \
                        uint32_t tq = tp + 0u;                                  \
                        float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                        float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                        a0 += (red[tq] * t0 + red[tq + 1u] * t1) -              \
                              (red[tq + 2u] * sxl + red[tq + 3u] * sxh);        \
                    }                                                           \
                    {                                                           \
                        uint32_t q = qk_w32(W, (o1 + bo + 4u + lane) * 4u);     \
                        uint32_t tq = tp + 32u;                                 \
                        float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                        float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                        a1 += (red[tq] * t0 + red[tq + 1u] * t1) -              \
                              (red[tq + 2u] * sxl + red[tq + 3u] * sxh);        \
                    }                                                           \
                    {                                                           \
                        uint32_t q = qk_w32(W, (o2 + bo + 4u + lane) * 4u);     \
                        uint32_t tq = tp + 64u;                                 \
                        float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                        float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                        a2 += (red[tq] * t0 + red[tq + 1u] * t1) -              \
                              (red[tq + 2u] * sxl + red[tq + 3u] * sxh);        \
                    }                                                           \
                    {                                                           \
                        uint32_t q = qk_w32(W, (o3 + bo + 4u + lane) * 4u);     \
                        uint32_t tq = tp + 96u;                                 \
                        float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                        float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                        a3 += (red[tq] * t0 + red[tq + 1u] * t1) -              \
                              (red[tq + 2u] * sxl + red[tq + 3u] * sxh);        \
                    }                                                           \
                    {                                                           \
                        uint32_t q = qk_w32(W, (o4 + bo + 4u + lane) * 4u);     \
                        uint32_t tq = tp + 128u;                                \
                        float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                        float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                        a4 += (red[tq] * t0 + red[tq + 1u] * t1) -              \
                              (red[tq + 2u] * sxl + red[tq + 3u] * sxh);        \
                    }                                                           \
                    {                                                           \
                        uint32_t q = qk_w32(W, (o5 + bo + 4u + lane) * 4u);     \
                        uint32_t tq = tp + 160u;                                \
                        float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                        float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                        a5 += (red[tq] * t0 + red[tq + 1u] * t1) -              \
                              (red[tq + 2u] * sxl + red[tq + 3u] * sxh);        \
                    }                                                           \
                    {                                                           \
                        uint32_t q = qk_w32(W, (o6 + bo + 4u + lane) * 4u);     \
                        uint32_t tq = tp + 192u;                                \
                        float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                        float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                        a6 += (red[tq] * t0 + red[tq + 1u] * t1) -              \
                              (red[tq + 2u] * sxl + red[tq + 3u] * sxh);        \
                    }                                                           \
                    {                                                           \
                        uint32_t q = qk_w32(W, (o7 + bo + 4u + lane) * 4u);     \
                        uint32_t tq = tp + 224u;                                \
                        float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                        float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                        a7 += (red[tq] * t0 + red[tq + 1u] * t1) -              \
                              (red[tq + 2u] * sxl + red[tq + 3u] * sxh);        \
                    }                                                           \
                    xo += 256u; bo += 36u; tp += 16u;                           \
                }                                                               \
                __syncthreads();                                                \
            }                                                                   \
            red[li * 8u + 0u] = a0;                                             \
            red[li * 8u + 1u] = a1;                                             \
            red[li * 8u + 2u] = a2;                                             \
            red[li * 8u + 3u] = a3;                                             \
            red[li * 8u + 4u] = a4;                                             \
            red[li * 8u + 5u] = a5;                                             \
            red[li * 8u + 6u] = a6;                                             \
            red[li * 8u + 7u] = a7;                                             \
            __syncthreads();                                                    \
            uint32_t pr = lane & 7u;                                            \
            uint32_t pb = (li - pr) * 8u + pr;                                  \
            float ps = (((red[pb + 0u] + red[pb + 8u]) + (red[pb + 16u] + red[pb + 24u])) + ((red[pb + 32u] + red[pb + 40u]) + (red[pb + 48u] + red[pb + 56u]))); \
            red[li * 8u + pr] = ps;                                             \
            __syncthreads();                                                    \
            if (lane < 8u) {                                                    \
                uint32_t row = rb + lane;                                       \
                if (row < n) {                                                  \
                    uint32_t sb = li * 8u + lane;                               \
                    Y[row] = ((red[sb + 0u] + red[sb + 64u]) + (red[sb + 128u] + red[sb + 192u])); \
                }                                                               \
            }                                                                   \
            __syncthreads();                                                    \
        }                                                                       \
    } while (0)

// q8b_rows_per_group 16 N0 N1 N2
__global__ void __launch_bounds__(64) q4k_gemv3(const uint8_t *W0, float *y0, int N0,
                          const uint8_t *W1, float *y1, int N1,
                          const uint8_t *W2, float *y2, int N2,
                          const float *x, int K)
{
    __shared__ float red[512];    /* table + reduction, 256 floats per warp */
    uint32_t li = threadIdx.x;
    uint32_t lane = li & 31u;
    uint32_t grp = li >> 5;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t m = lane >> 3;
    uint32_t xbase = m * 64u + (lane & 7u) * 4u;
    uint32_t nch = (unb + 1u) / 2u;
    uint32_t tbase = grp * 256u;
    uint32_t tm = lane & 3u;
    uint32_t sha = (tm & 1u) * 16u;
    uint32_t hi = tm >= 2u;
    uint32_t smask = hi ? 15u : 63u;
    uint32_t hmask = hi ? 48u : 0u;
    uint32_t tbl_l = (lane >> 2) & 1u;
    uint32_t trl = lane >> 3;
    uint32_t rowsA = W0 ? (uint32_t)N0 : 0u;
    uint32_t rowsB = W1 ? (uint32_t)N1 : 0u;
    uint32_t rowsC = W2 ? (uint32_t)N2 : 0u;
    uint32_t grpA = (rowsA + 15u) / 16u;
    uint32_t grpB = (rowsB + 15u) / 16u;
    uint32_t gid = blockIdx.x;
    if (gid < grpA) {
        Q4K_GEMV3_BODY(W0, y0, rowsA, gid * 16u);
    } else if (gid < grpA + grpB) {
        Q4K_GEMV3_BODY(W1, y1, rowsB, (gid - grpA) * 16u);
    } else {
        Q4K_GEMV3_BODY(W2, y2, rowsC, (gid - grpA - grpB) * 16u);
    }
}

/* Two-column three-matrix fused Q4_K GEMV (q4k_gemv3x2.comp): q/k/v of two
 * tokens in one launch; x holds 2*K floats and each y receives 2*N.  One
 * 64-thread workgroup owns 8 rows of ONE matrix (2 warps x 4 rows, each
 * warp walks the whole K range, no super-block split); the workgroup id
 * picks the matrix, null weights contribute zero groups.  The body is a
 * macro so all three branches keep the kernel-parameter pointer provenance
 * (same reason as Q4K_GEMV3_BODY).  Per-lane FP op order matches the .comp
 * exactly (no FMA contraction). */
#define Q4K_GEMV3X2_BODY(W, Y, N, BASE)                                       \
    do {                                                                        \
        uint32_t n = (N);                                                       \
        uint32_t base = (BASE);                                                 \
        if (base < n) {                                                         \
            uint32_t last = n - 1u;                                             \
            uint32_t rb = base + grp * 4u;                                      \
            uint32_t o0 = (rb + 0u < last ? rb + 0u : last) * unb * 36u;        \
            float a0 = 0.0f, sa0 = 0.0f;                                        \
            uint32_t o1 = (rb + 1u < last ? rb + 1u : last) * unb * 36u;        \
            float a1 = 0.0f, sa1 = 0.0f;                                        \
            uint32_t o2 = (rb + 2u < last ? rb + 2u : last) * unb * 36u;        \
            float a2 = 0.0f, sa2 = 0.0f;                                        \
            uint32_t o3 = (rb + 3u < last ? rb + 3u : last) * unb * 36u;        \
            float a3 = 0.0f, sa3 = 0.0f;                                        \
            uint32_t pt0 = (rb + trl < last ? rb + trl : last) * unb * 36u;     \
            uint32_t xo = xbase;                                                \
            uint32_t bo = 0u;                                                   \
            for (uint32_t ch = 0u; ch < nch; ch++) {                            \
                uint32_t cb = ch * 2u;                                          \
                uint32_t tblk = (cb + tbl_l < unb ? cb + tbl_l : unb - 1u) * 36u; \
                {                                                               \
                    uint32_t p = (pt0 + tblk) * 4u;                             \
                    uint32_t h0 = qk_w32(W, p), h1 = qk_w32(W, p + 4u), h2 = qk_w32(W, p + 8u), h3 = qk_w32(W, p + 12u); \
                    uint32_t ca = h1 >> sha, cb2 = h2 >> sha, cc = h3 >> sha;   \
                    uint32_t xs = hi ? cc : ca;                                 \
                    uint32_t xn = hi ? cc >> 4 : cb2;                           \
                    uint32_t s0 = (xs & smask) | ((ca >> 2) & hmask);           \
                    uint32_t n0 = (xn & smask) | ((cb2 >> 2) & hmask);          \
                    uint32_t s1 = ((xs >> 8) & smask) | ((ca >> 10) & hmask);   \
                    uint32_t n1 = ((xn >> 8) & smask) | ((cb2 >> 10) & hmask);  \
                    float d = qk_h2f((uint16_t)(h0 & 65535u));                  \
                    float dmin = qk_h2f((uint16_t)(h0 >> 16));                  \
                    uint32_t tq = tbase + lane * 4u;                            \
                    red[tq] = d * (float)(int)s0; red[tq + 1u] = d * (float)(int)s1; \
                    red[tq + 2u] = dmin * (float)(int)n0; red[tq + 3u] = dmin * (float)(int)n1; \
                }                                                               \
                __syncthreads();                                                \
                uint32_t cend = cb + 2u < unb ? cb + 2u : unb;                  \
                uint32_t tp = tbase + m * 4u;                                   \
                for (uint32_t b = cb; b < cend; b++) {                          \
                    float xl0 = x[xo + 0u], xl1 = x[xo + 1u];                   \
                    float xl2 = x[xo + 2u], xl3 = x[xo + 3u];                   \
                    float xh0 = x[xo + 32u], xh1 = x[xo + 33u];                 \
                    float xh2 = x[xo + 34u], xh3 = x[xo + 35u];                 \
                    uint32_t xo2 = xo + unb * 256u;                             \
                    float yl0 = x[xo2 + 0u], yl1 = x[xo2 + 1u];                 \
                    float yl2 = x[xo2 + 2u], yl3 = x[xo2 + 3u];                 \
                    float yh0 = x[xo2 + 32u], yh1 = x[xo2 + 33u];               \
                    float yh2 = x[xo2 + 34u], yh3 = x[xo2 + 35u];               \
                    float syl = ((yl0 + yl1) + (yl2 + yl3));                    \
                    float syh = ((yh0 + yh1) + (yh2 + yh3));                    \
                    float sxl = ((xl0 + xl1) + (xl2 + xl3));                    \
                    float sxh = ((xh0 + xh1) + (xh2 + xh3));                    \
                    {                                                           \
                        uint32_t q = qk_w32(W, (o0 + bo + 4u + lane) * 4u);     \
                        uint32_t tq = tp + 0u;                                  \
                        float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                        float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                        a0 += (red[tq] * t0 + red[tq + 1u] * t1) -              \
                              (red[tq + 2u] * sxl + red[tq + 3u] * sxh);        \
                        float u0 = (((float)(int)((q >> 0u) & 15u) * yl0 + (float)(int)((q >> 8u) & 15u) * yl1) + ((float)(int)((q >> 16u) & 15u) * yl2 + (float)(int)((q >> 24u) & 15u) * yl3)); \
                        float u1 = (((float)(int)((q >> 4u) & 15u) * yh0 + (float)(int)((q >> 12u) & 15u) * yh1) + ((float)(int)((q >> 20u) & 15u) * yh2 + (float)(int)((q >> 28u) & 15u) * yh3)); \
                        sa0 += (red[tq] * u0 + red[tq + 1u] * u1) -             \
                               (red[tq + 2u] * syl + red[tq + 3u] * syh);       \
                    }                                                           \
                    {                                                           \
                        uint32_t q = qk_w32(W, (o1 + bo + 4u + lane) * 4u);     \
                        uint32_t tq = tp + 32u;                                 \
                        float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                        float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                        a1 += (red[tq] * t0 + red[tq + 1u] * t1) -              \
                              (red[tq + 2u] * sxl + red[tq + 3u] * sxh);        \
                        float u0 = (((float)(int)((q >> 0u) & 15u) * yl0 + (float)(int)((q >> 8u) & 15u) * yl1) + ((float)(int)((q >> 16u) & 15u) * yl2 + (float)(int)((q >> 24u) & 15u) * yl3)); \
                        float u1 = (((float)(int)((q >> 4u) & 15u) * yh0 + (float)(int)((q >> 12u) & 15u) * yh1) + ((float)(int)((q >> 20u) & 15u) * yh2 + (float)(int)((q >> 28u) & 15u) * yh3)); \
                        sa1 += (red[tq] * u0 + red[tq + 1u] * u1) -             \
                               (red[tq + 2u] * syl + red[tq + 3u] * syh);       \
                    }                                                           \
                    {                                                           \
                        uint32_t q = qk_w32(W, (o2 + bo + 4u + lane) * 4u);     \
                        uint32_t tq = tp + 64u;                                 \
                        float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                        float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                        a2 += (red[tq] * t0 + red[tq + 1u] * t1) -              \
                              (red[tq + 2u] * sxl + red[tq + 3u] * sxh);        \
                        float u0 = (((float)(int)((q >> 0u) & 15u) * yl0 + (float)(int)((q >> 8u) & 15u) * yl1) + ((float)(int)((q >> 16u) & 15u) * yl2 + (float)(int)((q >> 24u) & 15u) * yl3)); \
                        float u1 = (((float)(int)((q >> 4u) & 15u) * yh0 + (float)(int)((q >> 12u) & 15u) * yh1) + ((float)(int)((q >> 20u) & 15u) * yh2 + (float)(int)((q >> 28u) & 15u) * yh3)); \
                        sa2 += (red[tq] * u0 + red[tq + 1u] * u1) -             \
                               (red[tq + 2u] * syl + red[tq + 3u] * syh);       \
                    }                                                           \
                    {                                                           \
                        uint32_t q = qk_w32(W, (o3 + bo + 4u + lane) * 4u);     \
                        uint32_t tq = tp + 96u;                                 \
                        float t0 = (((float)(int)((q >> 0u) & 15u) * xl0 + (float)(int)((q >> 8u) & 15u) * xl1) + ((float)(int)((q >> 16u) & 15u) * xl2 + (float)(int)((q >> 24u) & 15u) * xl3)); \
                        float t1 = (((float)(int)((q >> 4u) & 15u) * xh0 + (float)(int)((q >> 12u) & 15u) * xh1) + ((float)(int)((q >> 20u) & 15u) * xh2 + (float)(int)((q >> 28u) & 15u) * xh3)); \
                        a3 += (red[tq] * t0 + red[tq + 1u] * t1) -              \
                              (red[tq + 2u] * sxl + red[tq + 3u] * sxh);        \
                        float u0 = (((float)(int)((q >> 0u) & 15u) * yl0 + (float)(int)((q >> 8u) & 15u) * yl1) + ((float)(int)((q >> 16u) & 15u) * yl2 + (float)(int)((q >> 24u) & 15u) * yl3)); \
                        float u1 = (((float)(int)((q >> 4u) & 15u) * yh0 + (float)(int)((q >> 12u) & 15u) * yh1) + ((float)(int)((q >> 20u) & 15u) * yh2 + (float)(int)((q >> 28u) & 15u) * yh3)); \
                        sa3 += (red[tq] * u0 + red[tq + 1u] * u1) -             \
                               (red[tq + 2u] * syl + red[tq + 3u] * syh);       \
                    }                                                           \
                    xo += 256u; bo += 36u; tp += 16u;                           \
                }                                                               \
                __syncthreads();                                                \
            }                                                                   \
            red[li * 4u + 0u] = a0;                                             \
            red[li * 4u + 1u] = a1;                                             \
            red[li * 4u + 2u] = a2;                                             \
            red[li * 4u + 3u] = a3;                                             \
            red[256u + li * 4u + 0u] = sa0;                                     \
            red[256u + li * 4u + 1u] = sa1;                                     \
            red[256u + li * 4u + 2u] = sa2;                                     \
            red[256u + li * 4u + 3u] = sa3;                                     \
            __syncthreads();                                                    \
            uint32_t pr = lane & 3u;                                            \
            uint32_t pb = (li - pr) * 4u + pr;                                  \
            float ps0 = ((red[pb + 0u] + red[pb + 4u]) + (red[pb + 8u] + red[pb + 12u])); \
            red[li * 4u + pr] = ps0;                                            \
            float ps1 = ((red[256u + pb + 0u] + red[256u + pb + 4u]) + (red[256u + pb + 8u] + red[256u + pb + 12u])); \
            red[256u + li * 4u + pr] = ps1;                                     \
            __syncthreads();                                                    \
            if (lane < 4u) {                                                    \
                uint32_t row = rb + lane;                                       \
                if (row < n) {                                                  \
                    uint32_t sb = li * 4u + lane;                               \
                    Y[row] = (((red[sb + 0u] + red[sb + 16u]) + (red[sb + 32u] + red[sb + 48u])) + ((red[sb + 64u] + red[sb + 80u]) + (red[sb + 96u] + red[sb + 112u]))); \
                    Y[n + row] = (((red[256u + sb + 0u] + red[256u + sb + 16u]) + (red[256u + sb + 32u] + red[256u + sb + 48u])) + ((red[256u + sb + 64u] + red[256u + sb + 80u]) + (red[256u + sb + 96u] + red[256u + sb + 112u]))); \
                }                                                               \
            }                                                                   \
            __syncthreads();                                                    \
        }                                                                       \
    } while (0)

// q8b_rows_per_group 8 N0 N1 N2
__global__ void __launch_bounds__(64) q4k_gemv3x2(const uint8_t *W0, float *y0, int N0,
                          const uint8_t *W1, float *y1, int N1,
                          const uint8_t *W2, float *y2, int N2,
                          const float *x, int K)
{
    __shared__ float red[512];    /* tbl[0..256) + 2 reduction banks */
    uint32_t li = threadIdx.x;
    uint32_t lane = li & 31u;
    uint32_t grp = li >> 5;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t m = lane >> 3;
    uint32_t xbase = m * 64u + (lane & 7u) * 4u;
    uint32_t nch = (unb + 1u) / 2u;
    uint32_t tbase = grp * 128u;
    uint32_t tm = lane & 3u;
    uint32_t sha = (tm & 1u) * 16u;
    uint32_t hi = tm >= 2u;
    uint32_t smask = hi ? 15u : 63u;
    uint32_t hmask = hi ? 48u : 0u;
    uint32_t tbl_l = (lane >> 2) & 1u;
    uint32_t trl = lane >> 3;
    uint32_t rowsA = W0 ? (uint32_t)N0 : 0u;
    uint32_t rowsB = W1 ? (uint32_t)N1 : 0u;
    uint32_t rowsC = W2 ? (uint32_t)N2 : 0u;
    uint32_t grpA = (rowsA + 7u) / 8u;
    uint32_t grpB = (rowsB + 7u) / 8u;
    uint32_t gid = blockIdx.x;
    if (gid < grpA) {
        Q4K_GEMV3X2_BODY(W0, y0, rowsA, gid * 8u);
    } else if (gid < grpA + grpB) {
        Q4K_GEMV3X2_BODY(W1, y1, rowsB, (gid - grpA) * 8u);
    } else {
        Q4K_GEMV3X2_BODY(W2, y2, rowsC, (gid - grpA - grpB) * 8u);
    }
}
#undef Q4K_GEMV3X2_BODY
#endif /* KUDACC_QC */
#else

__global__ void q4k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    t4_run<32, 0>(W, y, N, NULL, NULL, 0, NULL, NULL, 0, x, K, 0, NULL, 0, NULL);
}

__global__ void q4k_gemv3(const uint8_t *W0, float *y0, int N0,
                          const uint8_t *W1, float *y1, int N1,
                          const uint8_t *W2, float *y2, int N2,
                          const float *x, int K)
{
    t4_run<32, 0>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, 0, NULL, 0, NULL);
}

/* Upload-time layout: [16-row group][super-block][16 headers][4 pairs of
 * 256-byte lane arrays].  Both quant loads then cover 256 consecutive bytes
 * per warp instead of 16 independent 32-byte row segments. */
__global__ void q4k_gemvr(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    t4_packed<32, 1>(W, y, N, NULL, NULL, 0, NULL, NULL, 0, x, K);
}

__global__ void q4k_gemv3r(const uint8_t *W0, float *y0, int N0,
                           const uint8_t *W1, float *y1, int N1,
                           const uint8_t *W2, float *y2, int N2,
                           const float *x, int K)
{
    t4_packed<32, 0>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K);
}

__global__ void q4k_gemv3r_rope(const uint8_t *W0, float *y0, int N0,
                                const uint8_t *W1, float *y1, int N1,
                                const uint8_t *W2, float *y2, int N2,
                                const float *x, int K,
                                const float *cs, int hd)
{
    t4_run<16, 1>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, 1, cs, hd, NULL);
}

/* Batched prefill: x holds T columns of K floats, y receives T columns of N. */
__global__ void q4k_gemv2r(const uint8_t *W, const float *x, float *y,
                           int N, int K)
{
    t4_runT<16, 2>(W, y, N, x, K);
}

__global__ void q4k_gemvc3r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t4_runT<10, 3>(W, y, N, x, K);
}

__global__ void q4k_gemvc6r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t4_runT<5, 6>(W, y, N, x, K);
}

__global__ void q4k_gemvc7r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t4_runT<5, 7>(W, y, N, x, K);
}

__global__ void q4k_gemvc8r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t4_runT<4, 8>(W, y, N, x, K);
}

/* Opt-in int16-activation prefill (LLM_Q4K_I16): 2 tokens per IMMA, half
 * the BT/registers of q4k_gemvc8r (24 warps/SM on sm_87). */
__global__ void q4k_gemvc8r2(const uint8_t *W, const float *x, float *y,
                             int N, int K)
{
    t4_runT2<4, 8>(W, y, N, x, K);
}

#endif /* KUDACC_PORTABLE */

#endif

#ifdef __cplusplus
}
#endif
