/*
 * q6k_gemv.cu - y = W * x with W in ggml Q6_K blocks, row-major [N, K].
 * K must be a multiple of 256.  Super-blocks (210 B = 256 weights) are
 * dequantized on the fly into the dot product, no per-thread scratch.
 *
 * GPU: the 8-bit integer tensor-core op (IMMA.16832), same shape as
 * q4k_gemv.  A warp owns 16 rows.  The 210-byte stride leaves blocks only
 * 2-byte aligned, so they are read as aligned 32-bit words and realigned
 * with one funnel shift per word.  Per 32-weight slot the 6-bit codes of 4
 * weights are merged into one word (one code per byte) and used as the u8 A
 * operand; x is quantized per super-block to 32-bit fixed point and split
 * into 4 balanced radix-256 digits per 16-weight scale group, the two groups
 * of a slot taking B columns 0..3 and 4..7.  Products are scaled by the int8
 * group scales in integer arithmetic.  The -32 code bias is the dot of the
 * 16 scale bytes with the 16-float sums of x: one more (s8 x s8) op per
 * super-block.  Tables are built per SEG super-blocks in shared memory.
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

#ifdef __cplusplus
extern "C" {
#endif

__device__ static inline float q6k_row_dot(const uint8_t *row, const float *x,
                                           int nb)
{
#ifdef KUDACC_PORTABLE
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 210;
        float d = qk_h2f(qk_rd16(blk + 208));
        const float *xb = x + (size_t)b * 256;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t *ql = blk + n / 2;
            const uint8_t *qh = blk + 128 + n / 4;
            const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
            for (int is = 0; is < 2; is++) {
                float s0 = d * (float)sc[is];
                float s1 = d * (float)sc[is + 2];
                float s2 = d * (float)sc[is + 4];
                float s3 = d * (float)sc[is + 6];
                const uint8_t *ql0 = ql + is * 16;
                const uint8_t *ql1 = ql0 + 32;
                const uint8_t *qhp = qh + is * 16;
                const float *x0 = xb + n + is * 16;
                for (int l = 0; l < 16; l++) {
                    uint8_t b0 = ql0[l], b1 = ql1[l], bh = qhp[l];
                    int q0 = ((int)(b0 & 0xFu) | (((int)(bh)      & 3) << 4)) - 32;
                    int q1 = ((int)(b1 & 0xFu) | (((int)(bh >> 2) & 3) << 4)) - 32;
                    int q2 = ((int)(b0 >> 4)   | (((int)(bh >> 4) & 3) << 4)) - 32;
                    int q3 = ((int)(b1 >> 4)   | (((int)(bh >> 6) & 3) << 4)) - 32;
                    acc += (s0 * (float)q0) * x0[l]
                         + (s1 * (float)q1) * x0[l + 32]
                         + (s2 * (float)q2) * x0[l + 64]
                         + (s3 * (float)q3) * x0[l + 96];
                }
            }
        }
    }
    return acc;
#else
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 210;
        float d = qk_h2f(qk_rd16(blk + 208));
        const float *xb = x + b * 256;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t *ql = blk + n / 2;
            const uint8_t *qh = blk + 128 + n / 4;
            const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                float dot = (float)sc[is]     * (float)qk_q6q(ql, qh, l, 0) * xb[n + l]
                          + (float)sc[is + 2] * (float)qk_q6q(ql, qh, l, 1) * xb[n + l + 32]
                          + (float)sc[is + 4] * (float)qk_q6q(ql, qh, l, 2) * xb[n + l + 64]
                          + (float)sc[is + 6] * (float)qk_q6q(ql, qh, l, 3) * xb[n + l + 96];
                acc += d * dot;
            }
        }
    }
    return acc;
#endif
}

#if defined(KUDACC_PORTABLE) && !defined(KUDACC_RV)
/* Word-load twin over the 212-byte padded layout (q6k_repack_pad appends 2
 * zero bytes per 210-byte block): 212 = 4*53, so every block stays 4-byte
 * aligned on a 4-aligned row base and ql/qh/scales/d load as whole uint32
 * words -- no funnel realignment (the 210-stride word-load attempt regressed
 * because the runtime shift forced extra w[q+1] loads).  One runtime-bound
 * loop walks 4-weight quads (one word each of ql0/ql1/qh), so only three
 * quant words are live at a time (unrolled word-dot bodies spill to TMU
 * scratch on V3D).  Math matches q6k_row_dot: quad step k is lane l = t*4+k
 * of the (n, is) 16-lane group. */
__device__ static inline float q6k_quad_dot(uint32_t a0, uint32_t a1,
                                            uint32_t h,
                                            float s0, float s1,
                                            float s2, float s3,
                                            const float *x0)
{
    float acc = 0.0f;
    for (int k = 0; k < 4; k++) {
        uint32_t b0 = (a0 >> (8 * k)) & 0xffu;
        uint32_t b1 = (a1 >> (8 * k)) & 0xffu;
        uint32_t bh = (h >> (8 * k)) & 0xffu;
        int q0 = (int)((b0 & 0xFu) | ((bh       & 3u) << 4)) - 32;
        int q1 = (int)((b1 & 0xFu) | (((bh >> 2) & 3u) << 4)) - 32;
        int q2 = (int)((b0 >> 4)   | (((bh >> 4) & 3u) << 4)) - 32;
        int q3 = (int)((b1 >> 4)   | (((bh >> 6) & 3u) << 4)) - 32;
        acc += (s0 * (float)q0) * x0[k]
             + (s1 * (float)q1) * x0[k + 32]
             + (s2 * (float)q2) * x0[k + 64]
             + (s3 * (float)q3) * x0[k + 96];
    }
    return acc;
}

/* signed scale byte from a word: the kudacc V3D path drops the (int8_t)
 * narrowing-cast sign extension (device probe: unsigned-scale fault model
 * reproduces the wrong dot exactly), so sign-extend arithmetically */
__device__ static inline float q6k_sc_w(uint32_t w, int idx)
{
    int v = (int)((w >> (8 * idx)) & 0xffu);
    return (float)(v - ((v & 0x80) << 1));
}

__device__ static inline float q6k_row_dot_w(const uint8_t *row, const float *x,
                                             int nb)
{
    float acc = 0.0f;
    float d = 0.0f, s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int g = 0; g < nb * 16; g++) {
        int b = g >> 4, r = g & 15;
        int n = (r >> 3) * 128, is = (r >> 2) & 1, t = r & 3;
        const uint8_t *blk = row + (size_t)b * 212;
        if (t == 0) {
            if (r == 0)
                d = qk_h2f((uint16_t)(*(const uint32_t *)(blk + 208) & 0xffffu));
            /* sc[is], sc[is+2] live in the first scale word, sc[is+4],
             * sc[is+6] in the second (both 4-aligned: 192 + n/16) */
            uint32_t sa = *(const uint32_t *)(blk + 192 + n / 16);
            uint32_t sb = *(const uint32_t *)(blk + 196 + n / 16);
            s0 = d * q6k_sc_w(sa, is);
            s1 = d * q6k_sc_w(sa, is + 2);
            s2 = d * q6k_sc_w(sb, is);
            s3 = d * q6k_sc_w(sb, is + 2);
        }
        const uint8_t *ql0 = blk + n / 2 + is * 16 + t * 4;
        uint32_t a0 = *(const uint32_t *)ql0;
        uint32_t a1 = *(const uint32_t *)(ql0 + 32);
        uint32_t h  = *(const uint32_t *)(blk + 128 + n / 4 + is * 16 + t * 4);
        const float *x0 = x + (size_t)b * 256 + n + is * 16 + t * 4;
        acc += q6k_quad_dot(a0, a1, h, s0, s1, s2, s3, x0);
    }
    return acc;
}

/* Split-K range twin of q6k_row_dot_w (212-byte padded layout): super-blocks
 * [b0, b1) only, same per-quad FP order; gemv_sk_red reduces the chunk
 * partials serially in chunk order (ids-verified association). */
__device__ static inline float q6k_row_dot_w_range(const uint8_t *row,
                                                   const float *x,
                                                   int b0, int b1)
{
    float acc = 0.0f;
    float d = 0.0f, s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int g = b0 * 16; g < b1 * 16; g++) {
        int b = g >> 4, r = g & 15;
        int n = (r >> 3) * 128, is = (r >> 2) & 1, t = r & 3;
        const uint8_t *blk = row + (size_t)b * 212;
        if (t == 0) {
            if (r == 0)
                d = qk_h2f((uint16_t)(*(const uint32_t *)(blk + 208) & 0xffffu));
            uint32_t sa = *(const uint32_t *)(blk + 192 + n / 16);
            uint32_t sb = *(const uint32_t *)(blk + 196 + n / 16);
            s0 = d * q6k_sc_w(sa, is);
            s1 = d * q6k_sc_w(sa, is + 2);
            s2 = d * q6k_sc_w(sb, is);
            s3 = d * q6k_sc_w(sb, is + 2);
        }
        const uint8_t *ql0 = blk + n / 2 + is * 16 + t * 4;
        uint32_t a0 = *(const uint32_t *)ql0;
        uint32_t a1 = *(const uint32_t *)(ql0 + 32);
        uint32_t h  = *(const uint32_t *)(blk + 128 + n / 4 + is * 16 + t * 4);
        const float *x0 = x + (size_t)b * 256 + n + is * 16 + t * 4;
        acc += q6k_quad_dot(a0, a1, h, s0, s1, s2, s3, x0);
    }
    return acc;
}

/* Split-K twin of the padded q6k_gemvw: one thread per (row, K-chunk). */
// v3d_grid_stride
__global__ void q6k_gemv_sk(const uint8_t *W, const float *x, float *part,
                            int N, int K, int S)
{
    int nb = K / 256, bc = nb / S;
    int n = N * S;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        int row = i / S, c = i - row * S;
        int b0 = c * bc, b1 = c == S - 1 ? nb : b0 + bc;
        part[i] = q6k_row_dot_w_range(W + (size_t)row * nb * 212, x, b0, b1);
    }
}
#endif

__device__ static inline float q6kr_row_dot(const uint8_t *W, const float *x,
                                            int row, int nb)
{
    int rg = row >> 4, gr = row & 15;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *G = W + ((size_t)rg * nb + b) * 3360;
        float d = qk_h2f(qk_rd16(G + 256 + gr * 2));
        const float *xb = x + b * 256;
        for (int n = 0; n < 256; n += 128) {
            int nh = n / 128;
            const int8_t *sc = (const int8_t *)(G + gr * 16) + nh * 8;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                float dot = (float)sc[is]     * (float)qk_q6qr(G, gr, nh, l, 0) * xb[n + l]
                          + (float)sc[is + 2] * (float)qk_q6qr(G, gr, nh, l, 1) * xb[n + l + 32]
                          + (float)sc[is + 4] * (float)qk_q6qr(G, gr, nh, l, 2) * xb[n + l + 64]
                          + (float)sc[is + 6] * (float)qk_q6qr(G, gr, nh, l, 3) * xb[n + l + 96];
                acc += d * dot;
            }
        }
    }
    return acc;
}

#ifdef KUDA_SIM
/* scalar reference over the 212-byte padded layout (same FP order as the
 * non-portable q6k_row_dot, block stride 212) */
__device__ static inline float q6k_row_dot_pad(const uint8_t *row,
                                               const float *x, int nb)
{
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 212;
        float d = qk_h2f(qk_rd16(blk + 208));
        const float *xb = x + (size_t)b * 256;
        for (int n = 0; n < 256; n += 128) {
            const uint8_t *ql = blk + n / 2;
            const uint8_t *qh = blk + 128 + n / 4;
            const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                float dot = (float)sc[is]     * (float)qk_q6q(ql, qh, l, 0) * xb[n + l]
                          + (float)sc[is + 2] * (float)qk_q6q(ql, qh, l, 1) * xb[n + l + 32]
                          + (float)sc[is + 4] * (float)qk_q6q(ql, qh, l, 2) * xb[n + l + 64]
                          + (float)sc[is + 6] * (float)qk_q6q(ql, qh, l, 3) * xb[n + l + 96];
                acc += d * dot;
            }
        }
    }
    return acc;
}

#ifndef KUDACC_QC
__global__ void q6k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N; i += nw)
        y[i] = q6k_row_dot(W + (size_t)i * nb * 210, x, nb);
}
#endif /* !KUDACC_QC */


__global__ void q6k_gemvw(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N; i += nw)
        y[i] = q6k_row_dot_pad(W + (size_t)i * nb * 212, x, nb);
}

__global__ void q6k_gemvr(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (lane != 0)
        return;
    for (int i = warp; i < N; i += nw)
        y[i] = q6kr_row_dot(W, x, i, nb);
}

__global__ void q6k_gemv3(const uint8_t *W0, float *y0, int N0,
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
        y0[i] = q6k_row_dot(W0 + (size_t)i * nb * 210, x, nb);
    for (int i = warp; i < N1; i += nw)
        y1[i] = q6k_row_dot(W1 + (size_t)i * nb * 210, x, nb);
    for (int i = warp; i < N2; i += nw)
        y2[i] = q6k_row_dot(W2 + (size_t)i * nb * 210, x, nb);
}

__global__ void q6k_gemv3r(const uint8_t *W0, float *y0, int N0,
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
        y0[i] = q6kr_row_dot(W0, x, i, nb);
    for (int i = warp; i < N1; i += nw)
        y1[i] = q6kr_row_dot(W1, x, i, nb);
    for (int i = warp; i < N2; i += nw)
        y2[i] = q6kr_row_dot(W2, x, i, nb);
}

__global__ void q6k_gemv2r(const uint8_t *W, const float *x, float *y,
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
            y[(size_t)c * N + i] = q6kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q6k_gemvc3r(const uint8_t *W, const float *x, float *y,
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
            y[(size_t)c * N + i] = q6kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q6k_gemvc6r(const uint8_t *W, const float *x, float *y,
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
            y[(size_t)c * N + i] = q6kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q6k_gemvc7r(const uint8_t *W, const float *x, float *y,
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
            y[(size_t)c * N + i] = q6kr_row_dot(W, x + (size_t)c * K, i, nb);
}

__global__ void q6k_gemvc8r(const uint8_t *W, const float *x, float *y,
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
            y[(size_t)c * N + i] = q6kr_row_dot(W, x + (size_t)c * K, i, nb);
}

float q6kr_row_dot_sim(const uint8_t *W, const float *x, int row, int nb)
{
    return q6kr_row_dot(W, x, row, nb);
}
#else
}
#define T6_LIM 2130706432.0f         /* 0x7f000000: |fixed point| bound */

#define T6_IMMA(c, a, b, z) asm volatile( \
    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};" \
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) \
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(z))
#define T6_IMMAS(c, a0, a1, b0, z) asm volatile( \
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%7,%7}, {%6,%7}, {%7,%7,%7,%7};" \
    : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) \
    : "r"(a0), "r"(a1), "r"(b0), "r"(z))

/* Keep the selected weight buffer attached to the pointer through inlining. */
__device__ static inline uint2 t6_w2(const uint8_t *blk, int k)
{
    int odd = (int)((uintptr_t)blk & 2);
    const uint32_t *w = (const uint32_t *)(blk - odd);
    uint32_t a = w[k], b = w[k + 1];
    if (!odd)
        return make_uint2(a, b);
    uint32_t c = w[k + 2];
    return make_uint2((a >> 16) | (b << 16), (b >> 16) | (c << 16));
}

__device__ static inline uint32_t t6_scale_word(const uint8_t *blk, int t)
{
    int odd = (int)((uintptr_t)blk & 2);
    const uint32_t *w = (const uint32_t *)(blk - odd);
    uint32_t a = w[48 + t];
    return odd ? (a >> 16) | (w[49 + t] << 16) : a;
}

#define T6_M0F 0x0f0f0f0fu
#define T6_M3F 0x3f3f3f3fu
/* one 6-bit code per byte: low nibbles of q, bits 5:4 of each byte of h */
#define T6_U(q, h) ((((q) & km) | ((h) & ~km)) & T6_M3F)

/* int8 scale j = 8*nh + 2*s + is of a block; s constant, is per lane */
__device__ static inline int t6_sc(uint32_t word, int s, int is)
{
    int sh = 8 * ((2 * s) & 3) + 8 * is;
    return (int)(word << (24 - sh)) >> 24;
}

/* slot s (0..3) of half nh: one op per slot, both scale groups */
#define T6_UNIT(nh, s, QA0, QA1, HA, QS, HS) do { \
    uint32_t a[4] = { T6_U(QS(QA0.x), HS(HA0.x)), T6_U(QS(QA1.x), HS(HA1.x)), \
                      T6_U(QS(QA0.y), HS(HA0.y)), T6_U(QS(QA1.y), HS(HA1.y)) }; \
    uint2 bb = bp[(b * 8 + (nh) * 4 + (s)) * bst]; \
    int c[4]; \
    T6_IMMA(c, a, bb, zero); \
    int s0 = t6_sc((s) < 2 ? sc0.x : sc0.y, (s), is); \
    int s1 = t6_sc((s) < 2 ? sc1.x : sc1.y, (s), is); \
    lo0 += s0 * c[0]; hi0 += s0 * c[1]; \
    lo1 += s1 * c[2]; hi1 += s1 * c[3]; \
} while (0)

#define T6_ID(v) (v)
#define T6_R4(v) ((v) >> 4)
#define T6_L4(v) ((v) << 4)
#define T6_L2(v) ((v) << 2)
#define T6_R2(v) ((v) >> 2)

#define T6_HALF(nh) do { \
    uint2 QA0 = t6_w2(k0, (nh) * 16 + 2 * t), QB0 = t6_w2(k0, (nh) * 16 + 8 + 2 * t); \
    uint2 HA0 = t6_w2(k0, 32 + (nh) * 8 + 2 * t); \
    uint2 QA1 = t6_w2(k1, (nh) * 16 + 2 * t), QB1 = t6_w2(k1, (nh) * 16 + 8 + 2 * t); \
    uint2 HA1 = t6_w2(k1, 32 + (nh) * 8 + 2 * t); \
    uint2 sc0 = t6_w2(k0, 48 + (nh) * 2), sc1 = t6_w2(k1, 48 + (nh) * 2); \
    T6_UNIT(nh, 0, QA0, QA1, HA, T6_ID, T6_L4); \
    T6_UNIT(nh, 1, QB0, QB1, HA, T6_ID, T6_L2); \
    T6_UNIT(nh, 2, QA0, QA1, HA, T6_R4, T6_ID); \
    T6_UNIT(nh, 3, QB0, QB1, HA, T6_R4, T6_R2); \
} while (0)

#define T6_HALFR(nh) do { \
    const uint8_t *Q = G + 288 + (nh) * 1024 + lane * 8; \
    uint2 QA0 = *(const uint2 *)Q, QB0 = *(const uint2 *)(Q + 512); \
    uint2 QA1 = *(const uint2 *)(Q + 256), QB1 = *(const uint2 *)(Q + 768); \
    const uint8_t *H = G + 2336 + (nh) * 512 + lane * 8; \
    uint2 HA0 = *(const uint2 *)H, HA1 = *(const uint2 *)(H + 256); \
    uint2 sc0 = *(const uint2 *)(G + g * 16 + (nh) * 8); \
    uint2 sc1 = *(const uint2 *)(G + (g + 8) * 16 + (nh) * 8); \
    T6_UNIT(nh, 0, QA0, QA1, HA, T6_ID, T6_L4); \
    T6_UNIT(nh, 1, QB0, QB1, HA, T6_ID, T6_L2); \
    T6_UNIT(nh, 2, QA0, QA1, HA, T6_R4, T6_ID); \
    T6_UNIT(nh, 3, QB0, QB1, HA, T6_R4, T6_R2); \
} while (0)

/* T x-columns against one weight read (packed layout).  The A operands (the
 * merged 6-bit codes) and the int8 group scales are fetched once per 16-row
 * group and reused for every column; only the B operand (that column's
 * radix-256 digit table) and the accumulators differ. */
#define T6_UNIT_T(nh, s, QA0, QA1, HA, QS, HS) do { \
    uint32_t a[4] = { T6_U(QS(QA0.x), HS(HA0.x)), T6_U(QS(QA1.x), HS(HA1.x)), \
                      T6_U(QS(QA0.y), HS(HA0.y)), T6_U(QS(QA1.y), HS(HA1.y)) }; \
    int s0 = t6_sc((s) < 2 ? sc0.x : sc0.y, (s), is); \
    int s1 = t6_sc((s) < 2 ? sc1.x : sc1.y, (s), is); \
    for (int q = 0; q < T; q++) { \
        uint2 bb = BT[base + (b * 8 + (nh) * 4 + (s)) * bst + q * bstride]; \
        int c[4]; \
        T6_IMMA(c, a, bb, zero); \
        lo[q][0] += s0 * c[0]; lo[q][1] += s0 * c[1]; \
        lo[q][2] += s1 * c[2]; lo[q][3] += s1 * c[3]; \
    } \
} while (0)

#define T6_HALFR_T(nh) do { \
    const uint8_t *Q = G + 288 + (nh) * 1024 + lane * 8; \
    uint2 QA0 = *(const uint2 *)Q, QB0 = *(const uint2 *)(Q + 512); \
    uint2 QA1 = *(const uint2 *)(Q + 256), QB1 = *(const uint2 *)(Q + 768); \
    const uint8_t *H = G + 2336 + (nh) * 512 + lane * 8; \
    uint2 HA0 = *(const uint2 *)H, HA1 = *(const uint2 *)(H + 256); \
    uint2 sc0 = *(const uint2 *)(G + g * 16 + (nh) * 8); \
    uint2 sc1 = *(const uint2 *)(G + (g + 8) * 16 + (nh) * 8); \
    T6_UNIT_T(nh, 0, QA0, QA1, HA, T6_ID, T6_L4); \
    T6_UNIT_T(nh, 1, QB0, QB1, HA, T6_ID, T6_L2); \
    T6_UNIT_T(nh, 2, QA0, QA1, HA, T6_R4, T6_ID); \
    T6_UNIT_T(nh, 3, QB0, QB1, HA, T6_R4, T6_R2); \
} while (0)

template<int SEG, int T>
__device__ __forceinline__ void t6_runT(const uint8_t *W, float *y, int N,
                                        const float *x, int K)
{
    __shared__ uint2 BT[T * (SEG * 8 * 16 + 1)];
    __shared__ uint32_t XB[T * SEG * 32];
    __shared__ float XS[T * SEG], XX[T * SEG];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int nb = K / 256;
    if (((uintptr_t)x & 15) != 0 || ((uintptr_t)W & 7) != 0 ||
        (blockDim.x & 31) != 0) {
        int stride = gridDim.x * blockDim.x;
        for (int c = 0; c < T; c++)
            for (int i = tid; i < N; i += stride)
                y[(size_t)c * N + i] = q6kr_row_dot(W, x + (size_t)c * K, i, nb);
        return;
    }
    int groups = (N + 15) / 16;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) >= groups)
        return;
    int is = t >> 1;
    float pw = (t & 1) ? 65536.0f : 1.0f;
    int zero = 0;
    uint32_t km = T6_M0F * (uint32_t)(nb > 0);
    int live = (g < 4) == (t < 2);
    int bstride = SEG * 8 * 16 + 1;
    int base = live ? is * 8 + (g & 3) * 2 + (t & 1) : SEG * 8 * 16;
    int bst = live ? 16 : 0;
    if (threadIdx.x == 0)
        for (int c = 0; c < T; c++)
            BT[c * bstride + SEG * 8 * 16] = make_uint2(0, 0);
    for (int sb0 = 0; sb0 < nb; sb0 += SEG) {
        int ns = nb - sb0 < SEG ? nb - sb0 : SEG;
        for (int e = threadIdx.x >> 5; e < T * ns; e += blockDim.x >> 5) {
            int b = e / T, c = e - b * T, slot = c * SEG + b;
            const float4 *p = (const float4 *)(x + (size_t)c * K +
                                              (sb0 + b) * 256 + lane * 8);
            float4 a = p[0], d = p[1];
            float v[8] = {a.x, a.y, a.z, a.w, d.x, d.y, d.z, d.w};
            float m = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; i++) m = fmaxf(m, fabsf(v[i]));
            float u0 = (a.x + a.y) + (a.z + a.w);
            float u1 = (d.x + d.y) + (d.z + d.w);
            /* Even lanes keep the four float4 sums in their original order. */
            float sum = u0 + u1;
            sum += __shfl_xor_sync(0xffffffffu, u0, 1);
            sum += __shfl_xor_sync(0xffffffffu, u1, 1);
            float mx = fabsf(sum);
            #pragma unroll
            for (int h = 16; h > 1; h >>= 1) {
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, h));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, h));
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            float qs = m > 0.0f ? T6_LIM / m : 0.0f;
            float qx = mx > 0.0f ? T6_LIM / mx : 0.0f;
            if (lane == 0) {
                XS[slot] = m / T6_LIM;
                XX[slot] = mx / T6_LIM;
            }
            uint32_t q[8];
            #pragma unroll
            for (int i = 0; i < 8; i++)
                q[i] = ((uint32_t)__float2int_rn(v[i] * qs) + 0x80808080u) ^ 0x80808080u;
            #pragma unroll
            for (int dg = 0; dg < 4; dg++) {
                uint32_t sel = (uint32_t)dg | ((uint32_t)(4 + dg) << 4);
                uint32_t b0 = __byte_perm(__byte_perm(q[0], q[1], sel),
                                          __byte_perm(q[2], q[3], sel), 0x5410u);
                uint32_t b1 = __byte_perm(__byte_perm(q[4], q[5], sel),
                                          __byte_perm(q[6], q[7], sel), 0x5410u);
                BT[c * bstride + (b * 8 + g) * 16 + (t >> 1) * 8 + dg * 2 +
                   (t & 1)] = make_uint2(b0, b1);
            }
            uint32_t r0 = ((uint32_t)__float2int_rn(sum * qx) + 0x80808080u) ^ 0x80808080u;
            uint32_t r1 = __shfl_xor_sync(0xffffffffu, r0, 2);
            uint32_t r2 = __shfl_xor_sync(0xffffffffu, r0, 4);
            uint32_t r3 = __shfl_xor_sync(0xffffffffu, r0, 6);
            if ((lane & 7) == 0) {
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                    uint32_t sel = (uint32_t)n | ((uint32_t)(4 + n) << 4);
                    XB[slot * 32 + n * 4 + (lane >> 3)] =
                        __byte_perm(__byte_perm(r0, r1, sel), __byte_perm(r2, r3, sel), 0x5410u);
                }
            }
            if (lane >= 16) XB[slot * 32 + lane] = 0;
        }
        __syncthreads();
        for (int lg = warp; lg < groups; lg += nw) {
            int i0 = lg * 16 + g, i1 = i0 + 8;
            float ra[T][2];
            for (int c = 0; c < T; c++)
                ra[c][0] = ra[c][1] = 0.0f;
            for (int b = 0; b < ns; b++) {
                int lo[T][4];
                for (int c = 0; c < T; c++)
                    lo[c][0] = lo[c][1] = lo[c][2] = lo[c][3] = 0;
                const uint8_t *G = W + ((size_t)lg * nb + sb0 + b) * 3360;
                T6_HALFR_T(0);
                T6_HALFR_T(1);
                uint32_t sa0 = *(const uint32_t *)(G + g * 16 + 4 * t);
                uint32_t sa1 = *(const uint32_t *)(G + (g + 8) * 16 + 4 * t);
                float fd0 = qk_h2f_hw(qk_rd16(G + 256 + g * 2));
                float fd1 = qk_h2f_hw(qk_rd16(G + 256 + (g + 8) * 2));
                for (int c = 0; c < T; c++) {
                    int cc[4];
                    T6_IMMAS(cc, sa0, sa1, XB[c * SEG * 32 + b * 32 + lane], zero);
                    float xs = XS[c * SEG + b], xx = 32.0f * XX[c * SEG + b];
                    float f0 = xs * ((float)lo[c][0] + 256.0f * (float)lo[c][1]) -
                               xx * (float)(cc[0] + 256 * cc[1]);
                    float f1 = xs * ((float)lo[c][2] + 256.0f * (float)lo[c][3]) -
                               xx * (float)(cc[2] + 256 * cc[3]);
                    ra[c][0] += fd0 * (pw * f0);
                    ra[c][1] += fd1 * (pw * f1);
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

/* Up to three matrices against the same x in one launch (q/k/v, gate/up):
 * the digit tables are built once and the 16-row groups of the matrices are
 * simply concatenated.  Unused matrices have N = 0. */
template<int SEG, bool SINGLE>
__device__ __forceinline__ void t6_run_at(const uint8_t *W0, float *y0, int N0,
                                          const uint8_t *W1, float *y1, int N1,
                                          const uint8_t *W2, float *y2, int N2,
                                          const float *x, int K, int packed,
                                          int wbase)
{
    __shared__ uint2 BT[SEG * 8 * 16 + 1];
    __shared__ uint32_t XB[SEG * 32];
    __shared__ float X[SEG * 16];
    __shared__ float M[SEG * 16];
    __shared__ float QF[SEG], XS[SEG], QX[SEG], XX[SEG];
    __shared__ float SP[256];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = (tid >> 5) - wbase, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = ((gridDim.x * blockDim.x) >> 5) - wbase;
    int nb = K / 256;
    if (((uintptr_t)x & 15) != 0 ||
        (((uintptr_t)W0 | (uintptr_t)W1 | (uintptr_t)W2) & 1) != 0 ||
        (blockDim.x & 31) != 0) {
        if (lane != 0)
            return;
        for (int i = warp; i < N0; i += nw)
            y0[i] = packed ? q6kr_row_dot(W0, x, i, nb) :
                             q6k_row_dot(W0 + (size_t)i * nb * 210, x, nb);
        for (int i = warp; i < N1; i += nw)
            y1[i] = packed ? q6kr_row_dot(W1, x, i, nb) :
                             q6k_row_dot(W1 + (size_t)i * nb * 210, x, nb);
        for (int i = warp; i < N2; i += nw)
            y2[i] = packed ? q6kr_row_dot(W2, x, i, nb) :
                             q6k_row_dot(W2 + (size_t)i * nb * 210, x, nb);
        return;
    }
    int ks = gridDim.y;
    if (ks > 1) {
        int wpb = blockDim.x >> 5;
        int groups = (N0 + 15) / 16;
        if (W1 != NULL || W2 != NULL || !packed || wpb > 16 ||
            (wpb % ks) != 0)
            return;
        int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
        int is = t >> 1;
        float pw = (t & 1) ? 65536.0f : 1.0f;
        int zero = 0;
        uint32_t km = T6_M0F * (uint32_t)(nb > 0);
        int live = (g < 4) == (t < 2);
        const uint2 *bp = live ? BT + (is * 8 + (g & 3) * 2 + (t & 1))
                               : BT + SEG * 8 * 16;
        int bst = live ? 16 : 0;
        if (threadIdx.x == 0)
            BT[SEG * 8 * 16] = make_uint2(0, 0);
        int wlocal = threadIdx.x >> 5;
        int gpb = wpb / ks;
        int part = wlocal % ks;
        int glocal = wlocal / ks;
        int bid = blockIdx.y * gridDim.x + blockIdx.x;
        int lg = bid * gpb + glocal;
        int active = lg < groups;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int sb0 = 0; sb0 < nb; sb0 += SEG) {
            int ns = nb - sb0 < SEG ? nb - sb0 : SEG;
            const float *xs0 = x + sb0 * 256;
            for (int j = threadIdx.x; j < ns * 16; j += blockDim.x) {
                const float4 *p = (const float4 *)(xs0 + j * 16);
                float s = 0.0f, m = 0.0f;
                for (int i = 0; i < 4; i++) {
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
                float m = 0.0f, mx = 0.0f;
                for (int i = 0; i < 16; i++) {
                    m = fmaxf(m, M[b * 16 + i]);
                    mx = fmaxf(mx, fabsf(X[b * 16 + i]));
                }
                QF[b] = m > 0.0f ? T6_LIM / m : 0.0f;
                XS[b] = m / T6_LIM;
                QX[b] = mx > 0.0f ? T6_LIM / mx : 0.0f;
                XX[b] = mx / T6_LIM;
            }
            __syncthreads();
            for (int e = threadIdx.x; e < ns * 32; e += blockDim.x) {
                int b = e >> 5, u = (e >> 2) & 7, tt = e & 3;
                float qs = QF[b];
                const float *xe = xs0 + b * 256 + (u >> 2) * 128 +
                                  (u & 3) * 32 + 8 * tt;
                uint32_t q[8];
                for (int i = 0; i < 8; i++)
                    q[i] = ((uint32_t)__float2int_rn(xe[i] * qs) + 0x80808080u) ^
                           0x80808080u;
                for (int dg = 0; dg < 4; dg++) {
                    uint32_t sel = (uint32_t)dg | ((uint32_t)(4 + dg) << 4);
                    uint32_t b0 = __byte_perm(__byte_perm(q[0], q[1], sel),
                                              __byte_perm(q[2], q[3], sel), 0x5410u);
                    uint32_t b1 = __byte_perm(__byte_perm(q[4], q[5], sel),
                                              __byte_perm(q[6], q[7], sel), 0x5410u);
                    BT[(b * 8 + u) * 16 + (tt >> 1) * 8 + dg * 2 + (tt & 1)] =
                        make_uint2(b0, b1);
                }
            }
            for (int e = threadIdx.x; e < ns * 32; e += blockDim.x) {
                int b = e >> 5, n = (e >> 2) & 7, tt = e & 3;
                uint32_t v = 0;
                if (n < 4) {
                    float qx = QX[b];
                    uint32_t q[4];
                    for (int i = 0; i < 4; i++)
                        q[i] = ((uint32_t)__float2int_rn(X[b * 16 + 4 * tt + i] * qx) +
                                0x80808080u) ^ 0x80808080u;
                    uint32_t sel = (uint32_t)n | ((uint32_t)(4 + n) << 4);
                    v = __byte_perm(__byte_perm(q[0], q[1], sel),
                                    __byte_perm(q[2], q[3], sel), 0x5410u);
                }
                XB[e] = v;
            }
            __syncthreads();
            if (active) {
                for (int b = part; b < ns; b += ks) {
                    int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
                    uint32_t sa0, sa1, d0, d1;
                    const uint8_t *G = W0 + ((size_t)lg * nb + sb0 + b) * 3360;
                    T6_HALFR(0);
                    T6_HALFR(1);
                    sa0 = *(const uint32_t *)(G + g * 16 + 4 * t);
                    sa1 = *(const uint32_t *)(G + (g + 8) * 16 + 4 * t);
                    d0 = qk_rd16(G + 256 + g * 2);
                    d1 = qk_rd16(G + 256 + (g + 8) * 2);
                    int cc[4];
                    T6_IMMAS(cc, sa0, sa1, XB[b * 32 + lane], zero);
                    float xs = XS[b], xx = 32.0f * XX[b];
                    float f0 = xs * ((float)lo0 + 256.0f * (float)hi0) -
                               xx * (float)(cc[0] + 256 * cc[1]);
                    float f1 = xs * ((float)lo1 + 256.0f * (float)hi1) -
                               xx * (float)(cc[2] + 256 * cc[3]);
                    acc0 += qk_h2f_hw(d0) * (pw * f0);
                    acc1 += qk_h2f_hw(d1) * (pw * f1);
                }
            }
            __syncthreads();
        }
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        if (t == 0) {
            SP[wlocal * 16 + g] = active ? acc0 : 0.0f;
            SP[wlocal * 16 + g + 8] = active ? acc1 : 0.0f;
        }
        __syncthreads();
        if (active && part == 0 && t == 0) {
            int base = wlocal - part;
            float s0 = SP[base * 16 + g], s1 = SP[base * 16 + g + 8];
            for (int p = 1; p < ks; p++) {
                s0 += SP[(base + p) * 16 + g];
                s1 += SP[(base + p) * 16 + g + 8];
            }
            int i0 = lg * 16 + g, i1 = i0 + 8;
            if (i0 < N0) y0[i0] = s0;
            if (i1 < N0) y0[i1] = s1;
        }
        return;
        return;
    }
    int G0 = (N0 + 15) / 16, G1 = (N1 + 15) / 16, G2 = (N2 + 15) / 16;
    int groups = G0 + G1 + G2;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) - wbase >= groups)
        return;
    int is = t >> 1;
    float pw = (t & 1) ? 65536.0f : 1.0f;
    int zero = 0;
    uint32_t km = T6_M0F * (uint32_t)(nb > 0);
    /* digit-table slot of the lane: digit g of group 0 for t<2, digit g-4 of
     * group 1 for t>=2, the zero entry otherwise */
    int live = (g < 4) == (t < 2);
    const uint2 *bp = live ? BT + (is * 8 + (g & 3) * 2 + (t & 1)) : BT + SEG * 8 * 16;
    int bst = live ? 16 : 0;
    if (threadIdx.x == 0)
        BT[SEG * 8 * 16] = make_uint2(0, 0);
    if (!SINGLE || nb == 0) {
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
    }
    __syncthreads();
    for (int sb0 = 0; sb0 < nb; sb0 += SEG) {
        int ns = nb - sb0 < SEG ? nb - sb0 : SEG;
        const float *xs0 = x + sb0 * 256;
        for (int j = threadIdx.x; j < ns * 16; j += blockDim.x) {
            const float4 *p = (const float4 *)(xs0 + j * 16);
            float s = 0.0f, m = 0.0f;
            for (int i = 0; i < 4; i++) {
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
            float m = 0.0f, mx = 0.0f;
            for (int i = 0; i < 16; i++) {
                m = fmaxf(m, M[b * 16 + i]);
                mx = fmaxf(mx, fabsf(X[b * 16 + i]));
            }
            QF[b] = m > 0.0f ? T6_LIM / m : 0.0f;
            XS[b] = m / T6_LIM;
            QX[b] = mx > 0.0f ? T6_LIM / mx : 0.0f;
            XX[b] = mx / T6_LIM;
        }
        __syncthreads();
        /* x digits: one thread per (super-block, slot, 8 weights) */
        for (int e = threadIdx.x; e < ns * 32; e += blockDim.x) {
            int b = e >> 5, u = (e >> 2) & 7, tt = e & 3;
            float qs = QF[b];
            const float *xe = xs0 + b * 256 + (u >> 2) * 128 + (u & 3) * 32 + 8 * tt;
            uint32_t q[8];
            for (int i = 0; i < 8; i++)
                q[i] = ((uint32_t)__float2int_rn(xe[i] * qs) + 0x80808080u) ^ 0x80808080u;
            for (int dg = 0; dg < 4; dg++) {
                uint32_t sel = (uint32_t)dg | ((uint32_t)(4 + dg) << 4);
                uint32_t b0 = __byte_perm(__byte_perm(q[0], q[1], sel),
                                          __byte_perm(q[2], q[3], sel), 0x5410u);
                uint32_t b1 = __byte_perm(__byte_perm(q[4], q[5], sel),
                                          __byte_perm(q[6], q[7], sel), 0x5410u);
                BT[(b * 8 + u) * 16 + (tt >> 1) * 8 + dg * 2 + (tt & 1)] = make_uint2(b0, b1);
            }
        }
        /* digits of the 16-float sums: lane (digit, 4 sums) */
        for (int e = threadIdx.x; e < ns * 32; e += blockDim.x) {
            int b = e >> 5, n = (e >> 2) & 7, tt = e & 3;
            uint32_t v = 0;
            if (n < 4) {
                float qx = QX[b];
                uint32_t q[4];
                for (int i = 0; i < 4; i++)
                    q[i] = ((uint32_t)__float2int_rn(X[b * 16 + 4 * tt + i] * qx) +
                            0x80808080u) ^ 0x80808080u;
                uint32_t sel = (uint32_t)n | ((uint32_t)(4 + n) << 4);
                v = __byte_perm(__byte_perm(q[0], q[1], sel),
                                __byte_perm(q[2], q[3], sel), 0x5410u);
            }
            XB[e] = v;
        }
        __syncthreads();
        for (int rg = warp; rg < groups; rg += nw) {
            const uint8_t *W = W0;
            float *y = y0;
            int N = N0, lg = rg;
            if (!SINGLE) {
                if (lg >= G0) {
                    lg -= G0; W = W1; y = y1; N = N1;
                    if (lg >= G1) {
                        lg -= G1; W = W2; y = y2; N = N2;
                    }
                }
            }
            int i0 = lg * 16 + g, i1 = i0 + 8;
            int r0 = i0 < N ? i0 : N - 1, r1 = i1 < N ? i1 : N - 1;
            float ra0 = 0.0f, ra1 = 0.0f;
            for (int b = 0; b < ns; b++) {
                int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
                uint32_t sa0, sa1, d0, d1;
                if (packed) {
                    const uint8_t *G = W + ((size_t)lg * nb + sb0 + b) * 3360;
                    T6_HALFR(0);
                    T6_HALFR(1);
                    sa0 = *(const uint32_t *)(G + g * 16 + 4 * t);
                    sa1 = *(const uint32_t *)(G + (g + 8) * 16 + 4 * t);
                    d0 = qk_rd16(G + 256 + g * 2);
                    d1 = qk_rd16(G + 256 + (g + 8) * 2);
                } else {
                    const uint8_t *k0 = W + ((size_t)r0 * nb + sb0 + b) * 210;
                    const uint8_t *k1 = W + ((size_t)r1 * nb + sb0 + b) * 210;
                    T6_HALF(0);
                    T6_HALF(1);
                    sa0 = t6_scale_word(k0, t);
                    sa1 = t6_scale_word(k1, t);
                    d0 = qk_rd16(k0 + 208);
                    d1 = qk_rd16(k1 + 208);
                }
                int cc[4];
                T6_IMMAS(cc, sa0, sa1, XB[b * 32 + lane], zero);
                float xs = XS[b], xx = 32.0f * XX[b];
                float f0 = xs * ((float)lo0 + 256.0f * (float)hi0) -
                           xx * (float)(cc[0] + 256 * cc[1]);
                float f1 = xs * ((float)lo1 + 256.0f * (float)hi1) -
                           xx * (float)(cc[2] + 256 * cc[3]);
                ra0 += qk_h2f_hw(d0) * (pw * f0);
                ra1 += qk_h2f_hw(d1) * (pw * f1);
            }
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 1);
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 2);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 1);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 2);
            if (t == 0) {
                if (SINGLE && sb0 == 0) {
                    if (i0 < N) y[i0] = ra0;
                    if (i1 < N) y[i1] = ra1;
                } else {
                    if (i0 < N) y[i0] += ra0;
                    if (i1 < N) y[i1] += ra1;
                }
            }
        }
        __syncthreads();
    }
}

template<int SEG>
__device__ __forceinline__ void t6_run_at_an(const uint8_t *W0, float *y0, int N0,
                                          const uint8_t *W1, float *y1, int N1,
                                          const uint8_t *W2, float *y2, int N2,
                                          const float *x, int K, int packed,
                                          int wbase)
{
    __shared__ uint2 BT[SEG * 8 * 16 + 1];
    __shared__ uint32_t XB[SEG * 32];
    __shared__ float X[SEG * 16];
    __shared__ float M[SEG * 16];
    __shared__ float QF[SEG], XS[SEG], QX[SEG], XX[SEG];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = (tid >> 5) - wbase, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int nw = ((gridDim.x * blockDim.x) >> 5) - wbase;
    int nb = K / 256;
    if (((uintptr_t)x & 15) != 0 ||
        (((uintptr_t)W0 | (uintptr_t)W1 | (uintptr_t)W2) & 1) != 0 ||
        (blockDim.x & 31) != 0) {
        if (lane != 0)
            return;
        for (int i = warp; i < N0; i += nw)
            y0[i] = packed ? q6kr_row_dot(W0, x, i, nb) :
                             q6k_row_dot(W0 + (size_t)i * nb * 210, x, nb);
        for (int i = warp; i < N1; i += nw)
            y1[i] = packed ? q6kr_row_dot(W1, x, i, nb) :
                             q6k_row_dot(W1 + (size_t)i * nb * 210, x, nb);
        for (int i = warp; i < N2; i += nw)
            y2[i] = packed ? q6kr_row_dot(W2, x, i, nb) :
                             q6k_row_dot(W2 + (size_t)i * nb * 210, x, nb);
        return;
    }
    int G0 = (N0 + 15) / 16, G1 = (N1 + 15) / 16, G2 = (N2 + 15) / 16;
    int groups = G0 + G1 + G2;
    if ((int)(blockIdx.x * (blockDim.x >> 5)) - wbase >= groups)
        return;
    int is = t >> 1;
    float pw = (t & 1) ? 65536.0f : 1.0f;
    int zero = 0;
    uint32_t km = T6_M0F * (uint32_t)(nb > 0);
    /* digit-table slot of the lane: digit g of group 0 for t<2, digit g-4 of
     * group 1 for t>=2, the zero entry otherwise */
    int live = (g < 4) == (t < 2);
    const uint2 *bp = live ? BT + (is * 8 + (g & 3) * 2 + (t & 1)) : BT + SEG * 8 * 16;
    int bst = live ? 16 : 0;
    if (threadIdx.x == 0)
        BT[SEG * 8 * 16] = make_uint2(0, 0);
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
        for (int j = threadIdx.x; j < ns * 16; j += blockDim.x) {
            const float4 *p = (const float4 *)(xs0 + j * 16);
            float s = 0.0f, m = 0.0f;
            for (int i = 0; i < 4; i++) {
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
            float m = 0.0f, mx = 0.0f;
            for (int i = 0; i < 16; i++) {
                m = fmaxf(m, M[b * 16 + i]);
                mx = fmaxf(mx, fabsf(X[b * 16 + i]));
            }
            QF[b] = m > 0.0f ? T6_LIM / m : 0.0f;
            XS[b] = m / T6_LIM;
            QX[b] = mx > 0.0f ? T6_LIM / mx : 0.0f;
            XX[b] = mx / T6_LIM;
        }
        __syncthreads();
        /* x digits: one thread per (super-block, slot, 8 weights) */
        for (int e = threadIdx.x; e < ns * 32; e += blockDim.x) {
            int b = e >> 5, u = (e >> 2) & 7, tt = e & 3;
            float qs = QF[b];
            const float *xe = xs0 + b * 256 + (u >> 2) * 128 + (u & 3) * 32 + 8 * tt;
            uint32_t q[8];
            for (int i = 0; i < 8; i++)
                q[i] = ((uint32_t)__float2int_rn(xe[i] * qs) + 0x80808080u) ^ 0x80808080u;
            for (int dg = 0; dg < 4; dg++) {
                uint32_t sel = (uint32_t)dg | ((uint32_t)(4 + dg) << 4);
                uint32_t b0 = __byte_perm(__byte_perm(q[0], q[1], sel),
                                          __byte_perm(q[2], q[3], sel), 0x5410u);
                uint32_t b1 = __byte_perm(__byte_perm(q[4], q[5], sel),
                                          __byte_perm(q[6], q[7], sel), 0x5410u);
                BT[(b * 8 + u) * 16 + (tt >> 1) * 8 + dg * 2 + (tt & 1)] = make_uint2(b0, b1);
            }
        }
        /* digits of the 16-float sums: lane (digit, 4 sums) */
        for (int e = threadIdx.x; e < ns * 32; e += blockDim.x) {
            int b = e >> 5, n = (e >> 2) & 7, tt = e & 3;
            uint32_t v = 0;
            if (n < 4) {
                float qx = QX[b];
                uint32_t q[4];
                for (int i = 0; i < 4; i++)
                    q[i] = ((uint32_t)__float2int_rn(X[b * 16 + 4 * tt + i] * qx) +
                            0x80808080u) ^ 0x80808080u;
                uint32_t sel = (uint32_t)n | ((uint32_t)(4 + n) << 4);
                v = __byte_perm(__byte_perm(q[0], q[1], sel),
                                __byte_perm(q[2], q[3], sel), 0x5410u);
            }
            XB[e] = v;
        }
        __syncthreads();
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
            float ra0 = 0.0f, ra1 = 0.0f;
            for (int b = 0; b < ns; b++) {
                int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
                uint32_t sa0, sa1, d0, d1;
                if (packed) {
                    const uint8_t *G = W + ((size_t)lg * nb + sb0 + b) * 3360;
                    T6_HALFR(0);
                    T6_HALFR(1);
                    sa0 = *(const uint32_t *)(G + g * 16 + 4 * t);
                    sa1 = *(const uint32_t *)(G + (g + 8) * 16 + 4 * t);
                    d0 = qk_rd16(G + 256 + g * 2);
                    d1 = qk_rd16(G + 256 + (g + 8) * 2);
                } else {
                    const uint8_t *k0 = W + ((size_t)r0 * nb + sb0 + b) * 210;
                    const uint8_t *k1 = W + ((size_t)r1 * nb + sb0 + b) * 210;
                    T6_HALF(0);
                    T6_HALF(1);
                    sa0 = t6_scale_word(k0, t);
                    sa1 = t6_scale_word(k1, t);
                    d0 = qk_rd16(k0 + 208);
                    d1 = qk_rd16(k1 + 208);
                }
                int cc[4];
                T6_IMMAS(cc, sa0, sa1, XB[b * 32 + lane], zero);
                float xs = XS[b], xx = 32.0f * XX[b];
                float f0 = xs * ((float)lo0 + 256.0f * (float)hi0) -
                           xx * (float)(cc[0] + 256 * cc[1]);
                float f1 = xs * ((float)lo1 + 256.0f * (float)hi1) -
                           xx * (float)(cc[2] + 256 * cc[3]);
                ra0 += qk_h2f_hw(d0) * (pw * f0);
                ra1 += qk_h2f_hw(d1) * (pw * f1);
            }
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 1);
            ra0 += __shfl_xor_sync(0xffffffffu, ra0, 2);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 1);
            ra1 += __shfl_xor_sync(0xffffffffu, ra1, 2);
            if (t == 0) {
                if (i0 < N) y[i0] += ra0;
                if (i1 < N) y[i1] += ra1;
            }
        }
        __syncthreads();
    }
}

template<int SEG>
__device__ __forceinline__ void t6_run(const uint8_t *W0, float *y0, int N0,
                                       const uint8_t *W1, float *y1, int N1,
                                       const uint8_t *W2, float *y2, int N2,
                                       const float *x, int K, int packed)
{
    t6_run_at<SEG, false>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, packed, 0);
}

extern "C" {

#ifdef KUDACC_PORTABLE
/* Portable path (kudacc): one warp per row, grid-stride.  Lane L takes
 * element L of each 32-lane group, so ql/qh and the four activation runs are
 * contiguous across the warp; the one-thread-per-row form read a byte at a
 * time with rows nb*210 apart.  blockDim.x must be a multiple of 32. */
// v3d_grid_stride
#ifndef KUDACC_QC
#if defined(KUDACC_RV) || defined(KUDACC_AMDGPU)
/* 32 lanes x 4 bytes covers the block's 128 ql bytes in one contiguous
 * request, where the byte-at-a-time version asked for 32 bytes at a time and
 * issued 22 loads per 8 weights instead of 6.  The layout is ggml's: within a
 * 128-weight chunk, ql byte m holds weight m in its low nibble and weight
 * m+64 in its high nibble, and qh byte (m % 32) holds the 2-bit field at
 * (m / 32) * 2. */
__global__ void q6k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int c = lane >> 4;          /* which block of the pair */
    int k = lane & 15;          /* which 8 ql bytes inside the block */
    int ck = k >> 3;            /* which 64-byte ql half, i.e. which chunk */
    int kk = k & 7;             /* which 8 ql bytes inside the chunk */
    int fo = 2 * (kk >> 2);           /* qh field offset of the low weights */
    int is = ck * 8 + (kk >> 1);      /* scale group */
    for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N;
         row += nw) {
        const uint8_t *rowp = W + (size_t)row * nb * 210;
        float acc = 0.0f;
        for (int b = 0; b < nb; b += 2) {
            int bb = b + c;
            if (bb >= nb)
                continue;
            const uint8_t *blk = rowp + (size_t)bb * 210;
            float d = qk_h2f(qk_rd16(blk + 208));
            uint64_t q = *(const uint64_t *)(blk + k * 8);
            uint64_t h = *(const uint64_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31));
            float s0 = d * (float)((const int8_t *)blk)[192 + is];
            float s1 = d * (float)((const int8_t *)blk)[192 + 4 + is];
            const float *xb = x + (size_t)bb * 256 + ck * 128 + kk * 8;
            float4 x0 = *(const float4 *)xb;
            float4 x1 = *(const float4 *)(xb + 4);
            float4 x2 = *(const float4 *)(xb + 64);
            float4 x3 = *(const float4 *)(xb + 68);
            float dl = 0.0f, xl = 0.0f, dh = 0.0f, xh = 0.0f;
#define Q6L(i, xv) { \
                int u = (int)((q >> (8 * (i))) & 0xF) | \
                        ((int)((h >> (8 * (i) + fo)) & 3) << 4); \
                dl += (float)u * (xv); \
                xl += (xv); }
#define Q6H(i, xv) { \
                int u = (int)((q >> (8 * (i) + 4)) & 0xF) | \
                        ((int)((h >> (8 * (i) + fo + 4)) & 3) << 4); \
                dh += (float)u * (xv); \
                xh += (xv); }
            Q6L(0, x0.x) Q6L(1, x0.y) Q6L(2, x0.z) Q6L(3, x0.w)
            Q6L(4, x1.x) Q6L(5, x1.y) Q6L(6, x1.z) Q6L(7, x1.w)
            Q6H(0, x2.x) Q6H(1, x2.y) Q6H(2, x2.z) Q6H(3, x2.w)
            Q6H(4, x3.x) Q6H(5, x3.y) Q6H(6, x3.z) Q6H(7, x3.w)
#undef Q6L
#undef Q6H
            acc += s0 * (dl - 32.0f * xl) + s1 * (dh - 32.0f * xh);
        }
        for (int k = 16; k > 0; k >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k);
        if (lane == 0)
            y[row] = acc;
    }
}

/* Q6_K GEMV with the -32 bias folded into each product (drops the two
 * x-sum accumulators).  Same probe/layout as q6k_gemv. */


/* q6k_gemv_v2 with 32-bit nibble extraction (avoids 64-bit variable
 * shifts on the packed quant words). */


/* Residual Q6_K GEMV with 32-bit nibble extraction and acc32 geometry. */

__global__ void q6k_gemv_res_w32(const uint8_t *W, const float *x, float *res,
                                 int N, int K)
{
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int c = lane >> 4;
    int k = lane & 15;
    int ck = k >> 3;
    int kk = k & 7;
    int fo = 2 * (kk >> 2);
    int is = ck * 8 + (kk >> 1);
    for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N;
         row += nw) {
        const uint8_t *rowp = W + (size_t)row * nb * 210;
        float acc = 0.0f;
        for (int b = 0; b < nb; b += 2) {
            int bb = b + c;
            if (bb >= nb)
                continue;
            const uint8_t *blk = rowp + (size_t)bb * 210;
            float d = qk_h2f(qk_rd16(blk + 208));
            uint64_t q64 = *(const uint64_t *)(blk + k * 8);
            uint64_t h64 = *(const uint64_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31));
            uint32_t q0 = (uint32_t)q64, q1 = (uint32_t)(q64 >> 32);
            uint32_t h0 = (uint32_t)h64, h1 = (uint32_t)(h64 >> 32);
            float s0 = d * (float)((const int8_t *)blk)[192 + is];
            float s1 = d * (float)((const int8_t *)blk)[196 + is];
            const float *xb = x + (size_t)bb * 256 + ck * 128 + kk * 8;
            float4 x0 = *(const float4 *)xb;
            float4 x1 = *(const float4 *)(xb + 4);
            float4 x2 = *(const float4 *)(xb + 64);
            float4 x3 = *(const float4 *)(xb + 68);
            float dl = 0.0f, dh = 0.0f;
            int u;
#define Q6R4(qw, hw, sh, xv) { u = (int)(((qw) >> (sh)) & 15u) | \
                ((int)(((hw) >> (sh)) & 3u) << 4); dl += (float)(u - 32) * (xv); }
            Q6R4(q0, h0 >> fo, 0, x0.x)
            Q6R4(q0, h0 >> fo, 8, x0.y)
            Q6R4(q0, h0 >> fo, 16, x0.z)
            Q6R4(q0, h0 >> fo, 24, x0.w)
            Q6R4(q1, h1 >> fo, 0, x1.x)
            Q6R4(q1, h1 >> fo, 8, x1.y)
            Q6R4(q1, h1 >> fo, 16, x1.z)
            Q6R4(q1, h1 >> fo, 24, x1.w)
#undef Q6R4
#define Q6R4H(qw, hw, sh, xv) { u = (int)(((qw) >> ((sh) + 4)) & 15u) | \
                ((int)(((hw) >> ((sh) + 4)) & 3u) << 4); dh += (float)(u - 32) * (xv); }
            Q6R4H(q0, h0 >> fo, 0, x2.x)
            Q6R4H(q0, h0 >> fo, 8, x2.y)
            Q6R4H(q0, h0 >> fo, 16, x2.z)
            Q6R4H(q0, h0 >> fo, 24, x2.w)
            Q6R4H(q1, h1 >> fo, 0, x3.x)
            Q6R4H(q1, h1 >> fo, 8, x3.y)
            Q6R4H(q1, h1 >> fo, 16, x3.z)
            Q6R4H(q1, h1 >> fo, 24, x3.w)
#undef Q6R4H
            acc += s0 * dl + s1 * dh;
        }
        for (int k2 = 16; k2 > 0; k2 >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k2);
        if (lane == 0)
            res[row] += acc;
    }
}




/* Interleaved-16 Q6 GEMV: one warp computes two adjacent rows of a 16-row
 * group; each half-warp owns one row, both share x loads and read the two
 * rows' super-blocks contiguously.  Requires the simple repack_q6k16 layout. */

__global__ void q6k_gemv_v2_i16_w32(const uint8_t *W, const float *x, float *y,
                                int N, int K)
{
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int c = lane >> 4;
    int k = lane & 15;
    int ck = k >> 3;
    int kk = k & 7;
    int fo = 2 * (kk >> 2);
    int is = ck * 8 + (kk >> 1);
    int nwarp = (gridDim.x * blockDim.x) >> 5;
    for (int rp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; rp * 2 < N;
         rp += nwarp) {
        int r0 = rp * 2;
        int r1 = r0 + 1;
        int row = (c == 0 || r1 >= N) ? r0 : r1;
        int rg = row >> 4;
        int ri = row & 15;
        const uint8_t *rowp = W + ((size_t)rg * nb * 16 + ri) * 210;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + (size_t)b * 16 * 210;
            float d = qk_h2f(qk_rd16(blk + 208));
            uint64_t q64 = *(const uint64_t *)(blk + k * 8);
            uint64_t h64 = *(const uint64_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31));
            uint32_t q0 = (uint32_t)q64, q1 = (uint32_t)(q64 >> 32);
            uint32_t h0 = (uint32_t)h64, h1 = (uint32_t)(h64 >> 32);
            float s0 = d * (float)((const int8_t *)blk)[192 + is];
            float s1 = d * (float)((const int8_t *)blk)[196 + is];
            const float *xb = x + (size_t)b * 256 + ck * 128 + kk * 8;
            float4 x0 = *(const float4 *)xb;
            float4 x1 = *(const float4 *)(xb + 4);
            float4 x2 = *(const float4 *)(xb + 64);
            float4 x3 = *(const float4 *)(xb + 68);
            float dl = 0.0f, dh = 0.0f;
            int uu;
#define Q6IW(qw, hw, sh, xv) { uu = (int)(((qw) >> (sh)) & 15u) | \
                        ((int)(((hw) >> (sh)) & 3u) << 4); dl += (float)(uu - 32) * (xv); }
            Q6IW(q0, h0 >> fo, 0, x0.x)
            Q6IW(q0, h0 >> fo, 8, x0.y)
            Q6IW(q0, h0 >> fo, 16, x0.z)
            Q6IW(q0, h0 >> fo, 24, x0.w)
            Q6IW(q1, h1 >> fo, 0, x1.x)
            Q6IW(q1, h1 >> fo, 8, x1.y)
            Q6IW(q1, h1 >> fo, 16, x1.z)
            Q6IW(q1, h1 >> fo, 24, x1.w)
#undef Q6IW
#define Q6IWH(qw, hw, sh, xv) { uu = (int)(((qw) >> ((sh) + 4)) & 15u) | \
                        ((int)(((hw) >> ((sh) + 4)) & 3u) << 4); dh += (float)(uu - 32) * (xv); }
            Q6IWH(q0, h0 >> fo, 0, x2.x)
            Q6IWH(q0, h0 >> fo, 8, x2.y)
            Q6IWH(q0, h0 >> fo, 16, x2.z)
            Q6IWH(q0, h0 >> fo, 24, x2.w)
            Q6IWH(q1, h1 >> fo, 0, x3.x)
            Q6IWH(q1, h1 >> fo, 8, x3.y)
            Q6IWH(q1, h1 >> fo, 16, x3.z)
            Q6IWH(q1, h1 >> fo, 24, x3.w)
#undef Q6IWH
            acc += s0 * dl + s1 * dh;
        }
        for (int k2 = 8; k2 > 0; k2 >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k2, 16);
        if (k == 0)
            y[row] = acc;
    }
}




__global__ void q6k_gemv_v2_i16_w32_sx_u2(const uint8_t *W, const float *x, float *y,
                                int N, int K)
{
    __shared__ float xs[2048];
    int tid = threadIdx.x;
    int nb = K / 256;
    {
        int n4 = K >> 2;
        const float4 *x4 = (const float4 *)x;
        float4 *s4 = (float4 *)xs;
        for (int j = tid; j < n4; j += blockDim.x) s4[j] = x4[j];
        __syncthreads();
    }
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int c = lane >> 4;
    int k = lane & 15;
    int ck = k >> 3;
    int kk = k & 7;
    int fo = 2 * (kk >> 2);
    int is = ck * 8 + (kk >> 1);
    int nwarp = (gridDim.x * blockDim.x) >> 5;
    for (int rp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; rp * 2 < N;
         rp += nwarp) {
        int r0 = rp * 2;
        int r1 = r0 + 1;
        int row = (c == 0 || r1 >= N) ? r0 : r1;
        int rg = row >> 4;
        int ri = row & 15;
        const uint8_t *rowp = W + ((size_t)rg * nb * 16 + ri) * 210;
        float acc = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + (size_t)b * 16 * 210;
            float d = qk_h2f(qk_rd16(blk + 208));
            uint32_t q0 = *(const uint32_t *)(blk + k * 8);
            uint32_t q1 = *(const uint32_t *)(blk + k * 8 + 4);
            uint32_t h0 = *(const uint32_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31));
            uint32_t h1 = *(const uint32_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31) + 4);
            float s0 = d * (float)((const int8_t *)blk)[192 + is];
            float s1 = d * (float)((const int8_t *)blk)[196 + is];
            const float *xb = xs + (size_t)b * 256 + ck * 128 + kk * 8;
            float4 x0 = *(const float4 *)xb;
            float4 x1 = *(const float4 *)(xb + 4);
            float4 x2 = *(const float4 *)(xb + 64);
            float4 x3 = *(const float4 *)(xb + 68);
            float dl = 0.0f, dh = 0.0f;
            int uu;
#define Q6IW(qw, hw, sh, xv) { uu = (int)(((qw) >> (sh)) & 15u) | \
                        ((int)(((hw) >> (sh)) & 3u) << 4); dl += (float)(uu - 32) * (xv); }
            Q6IW(q0, h0 >> fo, 0, x0.x)
            Q6IW(q0, h0 >> fo, 8, x0.y)
            Q6IW(q0, h0 >> fo, 16, x0.z)
            Q6IW(q0, h0 >> fo, 24, x0.w)
            Q6IW(q1, h1 >> fo, 0, x1.x)
            Q6IW(q1, h1 >> fo, 8, x1.y)
            Q6IW(q1, h1 >> fo, 16, x1.z)
            Q6IW(q1, h1 >> fo, 24, x1.w)
#undef Q6IW
#define Q6IWH(qw, hw, sh, xv) { uu = (int)(((qw) >> ((sh) + 4)) & 15u) | \
                        ((int)(((hw) >> ((sh) + 4)) & 3u) << 4); dh += (float)(uu - 32) * (xv); }
            Q6IWH(q0, h0 >> fo, 0, x2.x)
            Q6IWH(q0, h0 >> fo, 8, x2.y)
            Q6IWH(q0, h0 >> fo, 16, x2.z)
            Q6IWH(q0, h0 >> fo, 24, x2.w)
            Q6IWH(q1, h1 >> fo, 0, x3.x)
            Q6IWH(q1, h1 >> fo, 8, x3.y)
            Q6IWH(q1, h1 >> fo, 16, x3.z)
            Q6IWH(q1, h1 >> fo, 24, x3.w)
#undef Q6IWH
            acc += s0 * dl + s1 * dh;
        }
        for (int k2 = 8; k2 > 0; k2 >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k2, 16);
        if (k == 0)
            y[row] = acc;
    }
}
__global__ void q6k_gemv_v2_i16_w32_sx_u2_norm(const uint8_t *W,
        const float *x, float *y, int N, int K,
        const float *gamma, float eps)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    int tid = threadIdx.x;
    int bd = (int)blockDim.x;
    int lane_t = tid & 31, wid_t = tid >> 5;
    const float4 *x4 = (const float4 *)x;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)xs;
    int n4 = K >> 2;
    float ss = 0.0f;
    if (n4 <= 2 * bd) {
        int h0 = tid < n4, h1 = tid + bd < n4;
        float4 w0, w1;
        if (h0) { w0 = x4[tid]; ss += w0.x*w0.x + w0.y*w0.y + w0.z*w0.z + w0.w*w0.w; }
        if (h1) { w1 = x4[tid + bd]; ss += w1.x*w1.x + w1.y*w1.y + w1.z*w1.z + w1.w*w1.w; }
        __syncthreads();
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane_t == 0) red[wid_t] = ss;
        __syncthreads();
        int nw_t = (bd + 31) >> 5;
        if (wid_t == 0) {
            float v = (lane_t < nw_t) ? red[lane_t] : 0.0f;
            for (int o = 16; o; o >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane_t == 0) red[0] = v;
        }
        __syncthreads();
        float inv = rsqrtf(red[0] / (float)K + eps);
        if (h0) { int j = tid; float4 g = g4[j];
            s4[j] = make_float4(w0.x*inv*g.x, w0.y*inv*g.y, w0.z*inv*g.z, w0.w*inv*g.w); }
        if (h1) { int j = tid + bd; float4 g = g4[j];
            s4[j] = make_float4(w1.x*inv*g.x, w1.y*inv*g.y, w1.z*inv*g.z, w1.w*inv*g.w); }
    } else {
        for (int j = tid; j < n4; j += bd) {
            float4 w = x4[j];
            s4[j] = w;
            ss += w.x*w.x + w.y*w.y + w.z*w.z + w.w*w.w;
        }
        __syncthreads();
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane_t == 0) red[wid_t] = ss;
        __syncthreads();
        int nw_t = (bd + 31) >> 5;
        if (wid_t == 0) {
            float v = (lane_t < nw_t) ? red[lane_t] : 0.0f;
            for (int o = 16; o; o >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane_t == 0) red[0] = v;
        }
        __syncthreads();
        float inv = rsqrtf(red[0] / (float)K + eps);
        for (int j = tid; j < n4; j += bd) {
            float4 w = s4[j], g = g4[j];
            s4[j] = make_float4(w.x*inv*g.x, w.y*inv*g.y, w.z*inv*g.z, w.w*inv*g.w);
        }
    }
    __syncthreads();
    int lane = lane_t;
    int nb = K / 256;
    int nwarp = (gridDim.x * blockDim.x) >> 5;
    int c = lane >> 4;
    int k = lane & 15;
    int ck = k >> 3;
    int kk = k & 7;
    int fo = 2 * (kk >> 2);
    int is = ck * 8 + (kk >> 1);
    for (int rp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; rp * 2 < N;
         rp += nwarp) {
        int r0 = rp * 2;
        int r1 = r0 + 1;
        int row = (c == 0 || r1 >= N) ? r0 : r1;
        int rg = row >> 4;
        int ri = row & 15;
        const uint8_t *rowp = W + ((size_t)rg * nb * 16 + ri) * 210;
        float acc = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + (size_t)b * 16 * 210;
            float d = qk_h2f(qk_rd16(blk + 208));
            uint32_t q0 = *(const uint32_t *)(blk + k * 8);
            uint32_t q1 = *(const uint32_t *)(blk + k * 8 + 4);
            uint32_t h0 = *(const uint32_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31));
            uint32_t h1 = *(const uint32_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31) + 4);
            float s0 = d * (float)((const int8_t *)blk)[192 + is];
            float s1 = d * (float)((const int8_t *)blk)[196 + is];
            const float *xb = xs + (size_t)b * 256 + ck * 128 + kk * 8;
            float4 x0 = *(const float4 *)xb;
            float4 x1 = *(const float4 *)(xb + 4);
            float4 x2 = *(const float4 *)(xb + 64);
            float4 x3 = *(const float4 *)(xb + 68);
            float dl = 0.0f, dh = 0.0f;
            int uu;
#define Q6NW(qw, hw, sh, xv) { uu = (int)(((qw) >> (sh)) & 15u) | \
                        ((int)(((hw) >> (sh)) & 3u) << 4); dl += (float)(uu - 32) * (xv); }
            Q6NW(q0, h0 >> fo, 0, x0.x)
            Q6NW(q0, h0 >> fo, 8, x0.y)
            Q6NW(q0, h0 >> fo, 16, x0.z)
            Q6NW(q0, h0 >> fo, 24, x0.w)
            Q6NW(q1, h1 >> fo, 0, x1.x)
            Q6NW(q1, h1 >> fo, 8, x1.y)
            Q6NW(q1, h1 >> fo, 16, x1.z)
            Q6NW(q1, h1 >> fo, 24, x1.w)
#undef Q6NW
#define Q6NWH(qw, hw, sh, xv) { uu = (int)(((qw) >> ((sh) + 4)) & 15u) | \
                        ((int)(((hw) >> ((sh) + 4)) & 3u) << 4); dh += (float)(uu - 32) * (xv); }
            Q6NWH(q0, h0 >> fo, 0, x2.x)
            Q6NWH(q0, h0 >> fo, 8, x2.y)
            Q6NWH(q0, h0 >> fo, 16, x2.z)
            Q6NWH(q0, h0 >> fo, 24, x2.w)
            Q6NWH(q1, h1 >> fo, 0, x3.x)
            Q6NWH(q1, h1 >> fo, 8, x3.y)
            Q6NWH(q1, h1 >> fo, 16, x3.z)
            Q6NWH(q1, h1 >> fo, 24, x3.w)
#undef Q6NWH
            acc += s0 * dl + s1 * dh;
        }
        for (int k2 = 8; k2 > 0; k2 >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k2, 16);
        if (k == 0)
            y[row] = acc;
    }
}





/* q6k_gemv_v2 with the activation cached in shared memory per block (K<=2048):
 * weights stream through; x is read once per block instead of once per row. */


/* Wide-load Q6_K residual: four blocks per warp, eight lanes per block,
 * each lane loads 128-bit q/h chunks. */


/* Two output rows per warp: shares the x activation loads across the pair
 * (same lane mapping as q6k_gemv_v2). */

__global__ void q6k_gemv_v2_i16_w32_sx_u2_norm_arg(const uint8_t *W,
        const float *x, int N, int K,
        const float *gamma, float eps, float *pv, int *pi)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    __shared__ float sv[32];
    __shared__ int si[32];
    int tid = threadIdx.x;
    int bd = (int)blockDim.x;
    int lane_t = tid & 31, wid_t = tid >> 5;
    const float4 *x4 = (const float4 *)x;
    const float4 *g4 = (const float4 *)gamma;
    float4 *s4 = (float4 *)xs;
    int n4 = K >> 2;
    float ss = 0.0f;
    if (n4 <= 2 * bd) {
        int h0 = tid < n4, h1 = tid + bd < n4;
        float4 w0, w1;
        if (h0) { w0 = x4[tid]; ss += w0.x*w0.x + w0.y*w0.y + w0.z*w0.z + w0.w*w0.w; }
        if (h1) { w1 = x4[tid + bd]; ss += w1.x*w1.x + w1.y*w1.y + w1.z*w1.z + w1.w*w1.w; }
        __syncthreads();
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane_t == 0) red[wid_t] = ss;
        __syncthreads();
        int nw_t = (bd + 31) >> 5;
        if (wid_t == 0) {
            float v = (lane_t < nw_t) ? red[lane_t] : 0.0f;
            for (int o = 16; o; o >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane_t == 0) red[0] = v;
        }
        __syncthreads();
        float inv = rsqrtf(red[0] / (float)K + eps);
        if (h0) { int j = tid; float4 g = g4[j];
            s4[j] = make_float4(w0.x*inv*g.x, w0.y*inv*g.y, w0.z*inv*g.z, w0.w*inv*g.w); }
        if (h1) { int j = tid + bd; float4 g = g4[j];
            s4[j] = make_float4(w1.x*inv*g.x, w1.y*inv*g.y, w1.z*inv*g.z, w1.w*inv*g.w); }
    } else {
        for (int j = tid; j < n4; j += bd) {
            float4 w = x4[j];
            s4[j] = w;
            ss += w.x*w.x + w.y*w.y + w.z*w.z + w.w*w.w;
        }
        __syncthreads();
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane_t == 0) red[wid_t] = ss;
        __syncthreads();
        int nw_t = (bd + 31) >> 5;
        if (wid_t == 0) {
            float v = (lane_t < nw_t) ? red[lane_t] : 0.0f;
            for (int o = 16; o; o >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane_t == 0) red[0] = v;
        }
        __syncthreads();
        float inv = rsqrtf(red[0] / (float)K + eps);
        for (int j = tid; j < n4; j += bd) {
            float4 w = s4[j], g = g4[j];
            s4[j] = make_float4(w.x*inv*g.x, w.y*inv*g.y, w.z*inv*g.z, w.w*inv*g.w);
        }
    }
    __syncthreads();
    int lane = lane_t;
    int nb = K / 256;
    int nwarp = (gridDim.x * blockDim.x) >> 5;
    float bv = -3.402823466e38f;
    int bi = 0x7fffffff;
    int c = lane >> 4;
    int k = lane & 15;
    int ck = k >> 3;
    int kk = k & 7;
    int fo = 2 * (kk >> 2);
    int is = ck * 8 + (kk >> 1);
    for (int rp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; rp * 2 < N;
         rp += nwarp) {
        int r0 = rp * 2;
        int r1 = r0 + 1;
        int row = (c == 0 || r1 >= N) ? r0 : r1;
        int rg = row >> 4;
        int ri = row & 15;
        const uint8_t *rowp = W + ((size_t)rg * nb * 16 + ri) * 210;
        float acc = 0.0f;
#pragma unroll 2
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + (size_t)b * 16 * 210;
            float d = qk_h2f(qk_rd16(blk + 208));
            uint32_t q0 = *(const uint32_t *)(blk + k * 8);
            uint32_t q1 = *(const uint32_t *)(blk + k * 8 + 4);
            uint32_t h0 = *(const uint32_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31));
            uint32_t h1 = *(const uint32_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31) + 4);
            float s0 = d * (float)((const int8_t *)blk)[192 + is];
            float s1 = d * (float)((const int8_t *)blk)[196 + is];
            const float *xb = xs + (size_t)b * 256 + ck * 128 + kk * 8;
            float4 x0 = *(const float4 *)xb;
            float4 x1 = *(const float4 *)(xb + 4);
            float4 x2 = *(const float4 *)(xb + 64);
            float4 x3 = *(const float4 *)(xb + 68);
            float dl = 0.0f, dh = 0.0f;
            int uu;
#define Q6NW(qw, hw, sh, xv) { uu = (int)(((qw) >> (sh)) & 15u) | \
                        ((int)(((hw) >> (sh)) & 3u) << 4); dl += (float)(uu - 32) * (xv); }
            Q6NW(q0, h0 >> fo, 0, x0.x)
            Q6NW(q0, h0 >> fo, 8, x0.y)
            Q6NW(q0, h0 >> fo, 16, x0.z)
            Q6NW(q0, h0 >> fo, 24, x0.w)
            Q6NW(q1, h1 >> fo, 0, x1.x)
            Q6NW(q1, h1 >> fo, 8, x1.y)
            Q6NW(q1, h1 >> fo, 16, x1.z)
            Q6NW(q1, h1 >> fo, 24, x1.w)
#undef Q6NW
#define Q6NWH(qw, hw, sh, xv) { uu = (int)(((qw) >> ((sh) + 4)) & 15u) | \
                        ((int)(((hw) >> ((sh) + 4)) & 3u) << 4); dh += (float)(uu - 32) * (xv); }
            Q6NWH(q0, h0 >> fo, 0, x2.x)
            Q6NWH(q0, h0 >> fo, 8, x2.y)
            Q6NWH(q0, h0 >> fo, 16, x2.z)
            Q6NWH(q0, h0 >> fo, 24, x2.w)
            Q6NWH(q1, h1 >> fo, 0, x3.x)
            Q6NWH(q1, h1 >> fo, 8, x3.y)
            Q6NWH(q1, h1 >> fo, 16, x3.z)
            Q6NWH(q1, h1 >> fo, 24, x3.w)
#undef Q6NWH
            acc += s0 * dl + s1 * dh;
        }
        for (int k2 = 8; k2 > 0; k2 >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k2, 16);
        if (k == 0) {
            if (acc > bv || (acc == bv && row < bi)) { bv = acc; bi = row; }
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, o);
        int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int wid_b = tid >> 5;
    if (lane == 0) { sv[wid_b] = bv; si[wid_b] = bi; }
    __syncthreads();
    if (wid_b == 0) {
        int nbw = bd >> 5;
        float rv = (lane < nbw) ? sv[lane] : -3.402823466e38f;
        int ri = (lane < nbw) ? si[lane] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, rv, o);
            int oi = __shfl_down_sync(0xffffffffu, ri, o);
            if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
        }
        if (lane == 0) { pv[blockIdx.x] = rv; pi[blockIdx.x] = ri; }
    }
}





/* q6k_gemv_v2 with the activation cached in shared memory per block (K<=2048):
 * weights stream through; x is read once per block instead of once per row. */


/* Two output rows per warp: shares the x activation loads across the pair
 * (same lane mapping as q6k_gemv_v2). */

__global__ void q6k_gemv_res(const uint8_t *W, const float *x, float *res,
                             int N, int K)
{
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int c = lane >> 4;
    int k = lane & 15;
    int ck = k >> 3;
    int kk = k & 7;
    int fo = 2 * (kk >> 2);
    int is = ck * 8 + (kk >> 1);
    for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N;
         row += nw) {
        const uint8_t *rowp = W + (size_t)row * nb * 210;
        float acc = 0.0f;
        for (int b = 0; b < nb; b += 2) {
            int bb = b + c;
            if (bb >= nb)
                continue;
            const uint8_t *blk = rowp + (size_t)bb * 210;
            float d = qk_h2f(qk_rd16(blk + 208));
            uint64_t q = *(const uint64_t *)(blk + k * 8);
            uint64_t h = *(const uint64_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31));
            float s0 = d * (float)((const int8_t *)blk)[192 + is];
            float s1 = d * (float)((const int8_t *)blk)[192 + 4 + is];
            const float *xb = x + (size_t)bb * 256 + ck * 128 + kk * 8;
            float4 x0 = *(const float4 *)xb;
            float4 x1 = *(const float4 *)(xb + 4);
            float4 x2 = *(const float4 *)(xb + 64);
            float4 x3 = *(const float4 *)(xb + 68);
            float dl = 0.0f, dh = 0.0f;
#define Q6L3(i, xv) { int u = (int)((q >> (8 * (i))) & 0xF) | \
                        ((int)((h >> (8 * (i) + fo)) & 3) << 4); \
                      dl += (float)(u - 32) * (xv); }
#define Q6H3(i, xv) { int u = (int)((q >> (8 * (i) + 4)) & 0xF) | \
                        ((int)((h >> (8 * (i) + fo + 4)) & 3) << 4); \
                      dh += (float)(u - 32) * (xv); }
            Q6L3(0, x0.x) Q6L3(1, x0.y) Q6L3(2, x0.z) Q6L3(3, x0.w)
            Q6L3(4, x1.x) Q6L3(5, x1.y) Q6L3(6, x1.z) Q6L3(7, x1.w)
            Q6H3(0, x2.x) Q6H3(1, x2.y) Q6H3(2, x2.z) Q6H3(3, x2.w)
            Q6H3(4, x3.x) Q6H3(5, x3.y) Q6H3(6, x3.z) Q6H3(7, x3.w)
#undef Q6L3
#undef Q6H3
            acc += s0 * dl + s1 * dh;
        }
        for (int k2 = 16; k2 > 0; k2 >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k2);
        if (lane == 0)
            res[row] += acc;
    }
}


#ifdef KUDACC_AMDGPU
/* 16-row interleaved Q6_K layout: [row-group][super-block][row][210B]. */
__global__ void q6k_gemv_res16(const uint8_t *W, const float *x, float *res,
                             int N, int K)
{
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int c = lane >> 4;
    int k = lane & 15;
    int ck = k >> 3;
    int kk = k & 7;
    int fo = 2 * (kk >> 2);
    int is = ck * 8 + (kk >> 1);
    for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N;
         row += nw) {
        const uint8_t *rowp = W + (size_t)(row >> 4) * nb * 16 * 210;
        const int ri = row & 15;
        float acc = 0.0f;
        for (int b = 0; b < nb; b += 2) {
            int bb = b + c;
            if (bb >= nb)
                continue;
            const uint8_t *blk = rowp + ((size_t)bb * 16 + ri) * 210;
            float d = qk_h2f(qk_rd16(blk + 208));
            uint64_t q = *(const uint64_t *)(blk + k * 8);
            uint64_t h = *(const uint64_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31));
            float s0 = d * (float)((const int8_t *)blk)[192 + is];
            float s1 = d * (float)((const int8_t *)blk)[192 + 4 + is];
            const float *xb = x + (size_t)bb * 256 + ck * 128 + kk * 8;
            float4 x0 = *(const float4 *)xb;
            float4 x1 = *(const float4 *)(xb + 4);
            float4 x2 = *(const float4 *)(xb + 64);
            float4 x3 = *(const float4 *)(xb + 68);
            float dl = 0.0f, dh = 0.0f;
#define Q6L3(i, xv) { int u = (int)((q >> (8 * (i))) & 0xF) | \
                        ((int)((h >> (8 * (i) + fo)) & 3) << 4); \
                      dl += (float)(u - 32) * (xv); }
#define Q6H3(i, xv) { int u = (int)((q >> (8 * (i) + 4)) & 0xF) | \
                        ((int)((h >> (8 * (i) + fo + 4)) & 3) << 4); \
                      dh += (float)(u - 32) * (xv); }
            Q6L3(0, x0.x) Q6L3(1, x0.y) Q6L3(2, x0.z) Q6L3(3, x0.w)
            Q6L3(4, x1.x) Q6L3(5, x1.y) Q6L3(6, x1.z) Q6L3(7, x1.w)
            Q6H3(0, x2.x) Q6H3(1, x2.y) Q6H3(2, x2.z) Q6H3(3, x2.w)
            Q6H3(4, x3.x) Q6H3(5, x3.y) Q6H3(6, x3.z) Q6H3(7, x3.w)
#undef Q6L3
#undef Q6H3
            acc += s0 * dl + s1 * dh;
        }
        for (int k2 = 16; k2 > 0; k2 >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k2);
        if (lane == 0)
            res[row] += acc;
    }
}

/* Split-K Q6_K GEMV for small row counts (e.g. v projection): two warps per
 * row in a 64-thread block split the super-block pairs, then combine in
 * shared memory.  Doubles active warps while keeping each row local. */


__global__ void q6k_gemv16(const uint8_t *W, const float *x, float *y,
                           int N, int K)
{
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int is = lane >> 4;
    for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N;
         row += nw) {
        int rg = row >> 4, ri = row & 15;
        const uint8_t *rowp = W + ((size_t)rg * nb * 16 + ri) * 210;
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = rowp + (size_t)b * 3360;
            float d = qk_h2f(qk_rd16(blk + 208));
            const float *xb = x + b * 256;
            for (int n = 0; n < 256; n += 128) {
                const uint8_t *ql = blk + n / 2;
                const uint8_t *qh = blk + 128 + n / 4;
                const int8_t *sc = (const int8_t *)(blk + 192) + n / 16;
                int b0 = ql[lane], b1 = ql[lane + 32], h = qh[lane];
                int v0 = ((b0 & 0xF) | ((h & 3) << 4)) - 32;
                int v1 = ((b1 & 0xF) | (((h >> 2) & 3) << 4)) - 32;
                int v2 = ((b0 >> 4) | (((h >> 4) & 3) << 4)) - 32;
                int v3 = ((b1 >> 4) | (((h >> 6) & 3) << 4)) - 32;
                float dot = (float)sc[is] * (float)v0 * xb[n + lane]
                          + (float)sc[is + 2] * (float)v1 * xb[n + lane + 32]
                          + (float)sc[is + 4] * (float)v2 * xb[n + lane + 64]
                          + (float)sc[is + 6] * (float)v3 * xb[n + lane + 96];
                acc += d * dot;
            }
        }
        for (int k = 16; k > 0; k >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k);
        if (lane == 0)
            y[row] = acc;
    }
}
#endif
#elif defined(KUDACC_VK)
/* Pure 32-bit warp-32 cooperative Q6_K GEMV for Vulkan / GLSL SSBO word arrays
 * (avoids uint64_t narrowing in GLSL codegen and handles odd 210-byte super-
 * blocks that land at +2 byte halfword alignment via a two-word funnel). */
__device__ static inline uint32_t q6k_vk_word(const uint32_t *W32,
                                              size_t wbase, uint32_t woff,
                                              int odd)
{
    uint32_t lo = W32[wbase + woff];
    if (!odd)
        return lo;
    uint32_t hi = W32[wbase + woff + 1u];
    return (lo >> 16) | (hi << 16);
}

__device__ static inline float q6k_vk_scale(const uint32_t *W32,
                                            size_t wbase, int idx, int odd)
{
    int bo = idx + odd * 2;
    uint32_t w = W32[wbase + 48u + (uint32_t)(bo >> 2)];
    int v = (int)((w >> ((bo & 3) * 8)) & 0xffu);
    return (float)(v - ((v & 0x80) << 1));
}

__device__ static inline void q6k_vk_gemv_body(const uint8_t *W, const float *x,
                                               float *y, int N, int K,
                                               int padded212)
{
    const uint32_t *W32 = (const uint32_t *)W;
    int nb = K / 256;
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int c = lane >> 4;
    int k = lane & 15;
    int ck = k >> 3;
    int kk = k & 7;
    int fo = 2 * (kk >> 2);
    int is = ck * 8 + (kk >> 1);
    uint32_t qw = (uint32_t)(k * 2);
    uint32_t hw = (uint32_t)(32 + ck * 8 + (kk & 3) * 2);

    for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N;
         row += nw) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b += 2) {
            int bb = b + c;
            if (bb >= nb)
                continue;
            size_t bidx = (size_t)row * (size_t)nb + (size_t)bb;
            size_t wbase;
            int odd;
            if (padded212) {
                wbase = bidx * 53u;
                odd = 0;
            } else {
                wbase = (bidx >> 1) * 105u + (bidx & 1u) * 52u;
                odd = (int)(bidx & 1u);
            }
            uint16_t d16 = (uint16_t)((W32[wbase + 52u] >> (odd * 16)) & 0xffffu);
            float d = qk_h2f(d16);
            uint32_t q0 = q6k_vk_word(W32, wbase, qw, odd);
            uint32_t q1 = q6k_vk_word(W32, wbase, qw + 1u, odd);
            uint32_t h0 = q6k_vk_word(W32, wbase, hw, odd);
            uint32_t h1 = q6k_vk_word(W32, wbase, hw + 1u, odd);
            float s0 = d * q6k_vk_scale(W32, wbase, is, odd);
            float s1 = d * q6k_vk_scale(W32, wbase, is + 4, odd);
            const float *xb = x + (size_t)bb * 256 + ck * 128 + kk * 8;
            float4 x0 = *(const float4 *)xb;
            float4 x1 = *(const float4 *)(xb + 4);
            float4 x2 = *(const float4 *)(xb + 64);
            float4 x3 = *(const float4 *)(xb + 68);
            float dl = 0.0f, xl = 0.0f, dh = 0.0f, xh = 0.0f;
#define Q6VK_L(qw_, hw_, sh_, xv_) do { \
                uint32_t u_ = (((qw_) >> (sh_)) & 0xFu) | \
                              ((((hw_) >> ((sh_) + fo)) & 3u) << 4); \
                dl += (float)u_ * (xv_); \
                xl += (xv_); \
            } while (0)
#define Q6VK_H(qw_, hw_, sh_, xv_) do { \
                uint32_t u_ = (((qw_) >> ((sh_) + 4)) & 0xFu) | \
                              ((((hw_) >> ((sh_) + fo + 4)) & 3u) << 4); \
                dh += (float)u_ * (xv_); \
                xh += (xv_); \
            } while (0)
            Q6VK_L(q0, h0,  0, x0.x); Q6VK_L(q0, h0,  8, x0.y);
            Q6VK_L(q0, h0, 16, x0.z); Q6VK_L(q0, h0, 24, x0.w);
            Q6VK_L(q1, h1,  0, x1.x); Q6VK_L(q1, h1,  8, x1.y);
            Q6VK_L(q1, h1, 16, x1.z); Q6VK_L(q1, h1, 24, x1.w);
            Q6VK_H(q0, h0,  0, x2.x); Q6VK_H(q0, h0,  8, x2.y);
            Q6VK_H(q0, h0, 16, x2.z); Q6VK_H(q0, h0, 24, x2.w);
            Q6VK_H(q1, h1,  0, x3.x); Q6VK_H(q1, h1,  8, x3.y);
            Q6VK_H(q1, h1, 16, x3.z); Q6VK_H(q1, h1, 24, x3.w);
#undef Q6VK_L
#undef Q6VK_H
            acc += s0 * (dl - 32.0f * xl) + s1 * (dh - 32.0f * xh);
        }
        for (int k2 = 16; k2 > 0; k2 >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, k2);
        if (lane == 0)
            y[row] = acc;
    }
}

__global__ void q6k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    q6k_vk_gemv_body(W, x, y, N, K, 0);
}
#else
/* V3D CSD CL route: no warp shuffle, so the engine-contract q6k_gemv name
 * carries the scalar one-thread-per-row body over the 210-byte layout (the
 * byte-wise row dot: the 2-byte block stride defeats word loads).  The
 * decode hot path uses the 212-byte padded q6k_gemvw below. */
// v3d_grid_stride
__global__ void q6k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    int nb = K / 256;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x)
        y[i] = q6k_row_dot(W + (size_t)i * nb * 210, x, nb);
}
#endif /* KUDACC_RV */
#endif /* !KUDACC_QC */

#ifdef KUDACC_QC
/* read a 32-bit weight word at a BYTE offset (W is a uint8_t* byte-buffer
 * SSBO; the .comp's word offsets must be passed as byte offsets, word*4). */
__device__ static inline uint32_t q6k_w32(const uint8_t *p, uint32_t bo)
{
    return *(const uint32_t *)(p + bo);
}
/* Workgroup-cooperative Q6_K GEMV: a transcription of the generate.c
 * q6k_gemv.comp algorithm.  Each 64-thread slice owns 4 rows: 4 groups of
 * 16 lanes split the super-blocks (seg), each lane dots four 6-bit quant
 * words (low nibble | high two bits) against x with the inline 8-bit
 * scales; a shared-memory tree reduces the 16 lane partials per row and
 * sums the 4 segments.  blockDim may be any multiple of 64 (slices are
 * independent); the q8b_rows_per_group pragma lets the loader size the
 * grid to one pass over the rows.  The per-lane FP op order matches the
 * .comp exactly (no FMA contraction): greedy ids are bit-identical. */
// q8b_rows_per_group 4 N
__global__ void __launch_bounds__(64) q6k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    __shared__ float red[256];    /* 4 floats/thread, one 64-thread slice */
    uint32_t li = threadIdx.x;
    uint32_t lane = li & 15u;
    uint32_t grp = (li >> 4) & 3u;
    uint32_t seg = grp;
    uint32_t slice = li >> 6;
    uint32_t S = blockDim.x >> 6;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t groups = gridDim.x;
    uint32_t g = lane >> 3;
    uint32_t l0 = (lane & 7u) * 4u;
    uint32_t xbase = g * 128u + l0;
    uint32_t aoff = g * 16u + (lane & 7u);
    uint32_t hoff = 32u + g * 8u + (lane & 7u);
    uint32_t soff = 48u + g * 2u;
    uint32_t ssh = (l0 >> 4) * 8u;
    uint32_t n = (uint32_t)N;
    uint32_t last = n - 1u;
    for (uint32_t base = blockIdx.x * (S * 4u); base < n;
         base += groups * (S * 4u)) {
        uint32_t rb = base + slice * 4u + (grp >> 2) * 4u;
        uint32_t b0 = seg * unb / 4u;
        uint32_t b1 = (seg + 1u) * unb / 4u;
        uint32_t U = unb * 210u;
        uint32_t ob = rb * U;
        uint32_t oL = last * U;
        uint32_t o0 = ob + 0u * U < oL ? ob + 0u * U : oL;
        float a0 = 0.0f;
        uint32_t o1 = ob + 1u * U < oL ? ob + 1u * U : oL;
        float a1 = 0.0f;
        uint32_t o2 = ob + 2u * U < oL ? ob + 2u * U : oL;
        float a2 = 0.0f;
        uint32_t o3 = ob + 3u * U < oL ? ob + 3u * U : oL;
        float a3 = 0.0f;
        uint32_t xo = xbase + b0 * 256u;
        uint32_t bo = b0 * 210u;
        for (uint32_t b = b0; b < b1; b++) {
            float x0_0 = x[xo + 0u], x0_1 = x[xo + 1u], x0_2 = x[xo + 2u], x0_3 = x[xo + 3u];
            float sx0 = ((x0_0 + x0_1) + (x0_2 + x0_3));
            float x1_0 = x[xo + 32u], x1_1 = x[xo + 33u], x1_2 = x[xo + 34u], x1_3 = x[xo + 35u];
            float sx1 = ((x1_0 + x1_1) + (x1_2 + x1_3));
            float x2_0 = x[xo + 64u], x2_1 = x[xo + 65u], x2_2 = x[xo + 66u], x2_3 = x[xo + 67u];
            float sx2 = ((x2_0 + x2_1) + (x2_2 + x2_3));
            float x3_0 = x[xo + 96u], x3_1 = x[xo + 97u], x3_2 = x[xo + 98u], x3_3 = x[xo + 99u];
            float sx3 = ((x3_0 + x3_1) + (x3_2 + x3_3));
            {
                uint32_t blk = o0 + bo;
                uint32_t p = blk >> 2;
                uint32_t odd = (blk & 2u) != 0u;
                uint32_t qar0 = q6k_w32(W, (p + aoff + 0u) * 4u), qar1 = q6k_w32(W, (p + aoff + 1u) * 4u);
                uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;
                uint32_t qbr0 = q6k_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = q6k_w32(W, (p + aoff + 8u + 1u) * 4u);
                uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;
                uint32_t qhr0 = q6k_w32(W, (p + hoff + 0u) * 4u), qhr1 = q6k_w32(W, (p + hoff + 1u) * 4u);
                uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;
                uint32_t sr0 = q6k_w32(W, (p + soff + 0u) * 4u), sr1 = q6k_w32(W, (p + soff + 1u) * 4u), sr2 = q6k_w32(W, (p + soff + 2u) * 4u);
                uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;
                uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;
                uint32_t dw = q6k_w32(W, (p + 52u) * 4u);
                float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u));
                sc0 >>= ssh; sc1 >>= ssh;
                float f0 = d * (float)((int)(sc0 << 24) >> 24);
                float f1 = d * (float)((int)(sc0 << 8) >> 24);
                float f2 = d * (float)((int)(sc1 << 24) >> 24);
                float f3 = d * (float)((int)(sc1 << 8) >> 24);
                uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u);
                float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3));
                uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u);
                float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3));
                uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u);
                float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3));
                uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u);
                float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3));
                a0 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) +
                      (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3));
            }
            {
                uint32_t blk = o1 + bo;
                uint32_t p = blk >> 2;
                uint32_t odd = (blk & 2u) != 0u;
                uint32_t qar0 = q6k_w32(W, (p + aoff + 0u) * 4u), qar1 = q6k_w32(W, (p + aoff + 1u) * 4u);
                uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;
                uint32_t qbr0 = q6k_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = q6k_w32(W, (p + aoff + 8u + 1u) * 4u);
                uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;
                uint32_t qhr0 = q6k_w32(W, (p + hoff + 0u) * 4u), qhr1 = q6k_w32(W, (p + hoff + 1u) * 4u);
                uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;
                uint32_t sr0 = q6k_w32(W, (p + soff + 0u) * 4u), sr1 = q6k_w32(W, (p + soff + 1u) * 4u), sr2 = q6k_w32(W, (p + soff + 2u) * 4u);
                uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;
                uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;
                uint32_t dw = q6k_w32(W, (p + 52u) * 4u);
                float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u));
                sc0 >>= ssh; sc1 >>= ssh;
                float f0 = d * (float)((int)(sc0 << 24) >> 24);
                float f1 = d * (float)((int)(sc0 << 8) >> 24);
                float f2 = d * (float)((int)(sc1 << 24) >> 24);
                float f3 = d * (float)((int)(sc1 << 8) >> 24);
                uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u);
                float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3));
                uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u);
                float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3));
                uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u);
                float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3));
                uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u);
                float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3));
                a1 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) +
                      (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3));
            }
            {
                uint32_t blk = o2 + bo;
                uint32_t p = blk >> 2;
                uint32_t odd = (blk & 2u) != 0u;
                uint32_t qar0 = q6k_w32(W, (p + aoff + 0u) * 4u), qar1 = q6k_w32(W, (p + aoff + 1u) * 4u);
                uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;
                uint32_t qbr0 = q6k_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = q6k_w32(W, (p + aoff + 8u + 1u) * 4u);
                uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;
                uint32_t qhr0 = q6k_w32(W, (p + hoff + 0u) * 4u), qhr1 = q6k_w32(W, (p + hoff + 1u) * 4u);
                uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;
                uint32_t sr0 = q6k_w32(W, (p + soff + 0u) * 4u), sr1 = q6k_w32(W, (p + soff + 1u) * 4u), sr2 = q6k_w32(W, (p + soff + 2u) * 4u);
                uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;
                uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;
                uint32_t dw = q6k_w32(W, (p + 52u) * 4u);
                float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u));
                sc0 >>= ssh; sc1 >>= ssh;
                float f0 = d * (float)((int)(sc0 << 24) >> 24);
                float f1 = d * (float)((int)(sc0 << 8) >> 24);
                float f2 = d * (float)((int)(sc1 << 24) >> 24);
                float f3 = d * (float)((int)(sc1 << 8) >> 24);
                uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u);
                float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3));
                uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u);
                float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3));
                uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u);
                float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3));
                uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u);
                float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3));
                a2 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) +
                      (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3));
            }
            {
                uint32_t blk = o3 + bo;
                uint32_t p = blk >> 2;
                uint32_t odd = (blk & 2u) != 0u;
                uint32_t qar0 = q6k_w32(W, (p + aoff + 0u) * 4u), qar1 = q6k_w32(W, (p + aoff + 1u) * 4u);
                uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;
                uint32_t qbr0 = q6k_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = q6k_w32(W, (p + aoff + 8u + 1u) * 4u);
                uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;
                uint32_t qhr0 = q6k_w32(W, (p + hoff + 0u) * 4u), qhr1 = q6k_w32(W, (p + hoff + 1u) * 4u);
                uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;
                uint32_t sr0 = q6k_w32(W, (p + soff + 0u) * 4u), sr1 = q6k_w32(W, (p + soff + 1u) * 4u), sr2 = q6k_w32(W, (p + soff + 2u) * 4u);
                uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;
                uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;
                uint32_t dw = q6k_w32(W, (p + 52u) * 4u);
                float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u));
                sc0 >>= ssh; sc1 >>= ssh;
                float f0 = d * (float)((int)(sc0 << 24) >> 24);
                float f1 = d * (float)((int)(sc0 << 8) >> 24);
                float f2 = d * (float)((int)(sc1 << 24) >> 24);
                float f3 = d * (float)((int)(sc1 << 8) >> 24);
                uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u);
                float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3));
                uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u);
                float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3));
                uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u);
                float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3));
                uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u);
                float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3));
                a3 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) +
                      (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3));
            }
            xo += 256u;
            bo += 210u;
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
            float pg = ((red[sb + 0u] + red[sb + 16u]) + (red[sb + 32u] + red[sb + 48u]));
            red[sb] = pg;
        }
        __syncthreads();
        if (seg == 0u && lane < 4u) {
            uint32_t row = rb + lane;
            if (row < n) {
                uint32_t sb = li * 4u + lane;
                y[row] = ((red[sb + 0u] + red[sb + 64u]) + (red[sb + 128u] + red[sb + 192u]));
            }
        }
        __syncthreads();
    }
}

/* Two-column Q6_K GEMV (q6k_gemv2.comp): x holds two K-float columns back
 * to back, y receives y[row] and y[n+row].  Same cooperative form as
 * q6k_gemv above with a second accumulator bank sharing each quant decode;
 * the per-lane FP op order matches the .comp exactly (no FMA contraction),
 * so greedy decode ids stay bit-identical to the generate.c image. */
// q8b_rows_per_group 4 N
__global__ void __launch_bounds__(64) q6k_gemv2(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    __shared__ float red[512];    /* two 256-float banks, one 64-thread slice */
    uint32_t li = threadIdx.x;
    uint32_t lane = li & 15u;
    uint32_t grp = (li >> 4) & 3u;
    uint32_t seg = grp;
    uint32_t slice = li >> 6;
    uint32_t S = blockDim.x >> 6;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t groups = gridDim.x;
    uint32_t g = lane >> 3;
    uint32_t l0 = (lane & 7u) * 4u;
    uint32_t xbase = g * 128u + l0;
    uint32_t aoff = g * 16u + (lane & 7u);
    uint32_t hoff = 32u + g * 8u + (lane & 7u);
    uint32_t soff = 48u + g * 2u;
    uint32_t ssh = (l0 >> 4) * 8u;
    uint32_t n = (uint32_t)N;
    uint32_t last = n - 1u;
    for (uint32_t base = blockIdx.x * (S * 4u); base < n;
         base += groups * (S * 4u)) {
        uint32_t rb = base + slice * 4u;
        uint32_t b0 = seg * unb / 4u;
        uint32_t b1 = (seg + 1u) * unb / 4u;
        uint32_t U = unb * 210u;
        uint32_t ob = rb * U;
        uint32_t oL = last * U;
        uint32_t o0 = ob + 0u * U < oL ? ob + 0u * U : oL;
        float a0 = 0.0f;
        float sa0 = 0.0f;
        uint32_t o1 = ob + 1u * U < oL ? ob + 1u * U : oL;
        float a1 = 0.0f;
        float sa1 = 0.0f;
        uint32_t o2 = ob + 2u * U < oL ? ob + 2u * U : oL;
        float a2 = 0.0f;
        float sa2 = 0.0f;
        uint32_t o3 = ob + 3u * U < oL ? ob + 3u * U : oL;
        float a3 = 0.0f;
        float sa3 = 0.0f;
        uint32_t xo = xbase + b0 * 256u;
        uint32_t bo = b0 * 210u;
        for (uint32_t b = b0; b < b1; b++) {
            float x0_0 = x[xo + 0u], x0_1 = x[xo + 1u], x0_2 = x[xo + 2u], x0_3 = x[xo + 3u];
            float sx0 = ((x0_0 + x0_1) + (x0_2 + x0_3));
            float x1_0 = x[xo + 32u], x1_1 = x[xo + 33u], x1_2 = x[xo + 34u], x1_3 = x[xo + 35u];
            float sx1 = ((x1_0 + x1_1) + (x1_2 + x1_3));
            float x2_0 = x[xo + 64u], x2_1 = x[xo + 65u], x2_2 = x[xo + 66u], x2_3 = x[xo + 67u];
            float sx2 = ((x2_0 + x2_1) + (x2_2 + x2_3));
            float x3_0 = x[xo + 96u], x3_1 = x[xo + 97u], x3_2 = x[xo + 98u], x3_3 = x[xo + 99u];
            float sx3 = ((x3_0 + x3_1) + (x3_2 + x3_3));
            uint32_t xo2 = xo + unb * 256u;
            float y0_0 = x[xo2 + 0u], y0_1 = x[xo2 + 1u], y0_2 = x[xo2 + 2u], y0_3 = x[xo2 + 3u];
            float sy0 = ((y0_0 + y0_1) + (y0_2 + y0_3));
            float y1_0 = x[xo2 + 32u], y1_1 = x[xo2 + 33u], y1_2 = x[xo2 + 34u], y1_3 = x[xo2 + 35u];
            float sy1 = ((y1_0 + y1_1) + (y1_2 + y1_3));
            float y2_0 = x[xo2 + 64u], y2_1 = x[xo2 + 65u], y2_2 = x[xo2 + 66u], y2_3 = x[xo2 + 67u];
            float sy2 = ((y2_0 + y2_1) + (y2_2 + y2_3));
            float y3_0 = x[xo2 + 96u], y3_1 = x[xo2 + 97u], y3_2 = x[xo2 + 98u], y3_3 = x[xo2 + 99u];
            float sy3 = ((y3_0 + y3_1) + (y3_2 + y3_3));
            {
                uint32_t blk = o0 + bo;
                uint32_t p = blk >> 2;
                uint32_t odd = (blk & 2u) != 0u;
                uint32_t qar0 = q6k_w32(W, (p + aoff + 0u) * 4u), qar1 = q6k_w32(W, (p + aoff + 1u) * 4u);
                uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;
                uint32_t qbr0 = q6k_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = q6k_w32(W, (p + aoff + 8u + 1u) * 4u);
                uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;
                uint32_t qhr0 = q6k_w32(W, (p + hoff + 0u) * 4u), qhr1 = q6k_w32(W, (p + hoff + 1u) * 4u);
                uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;
                uint32_t sr0 = q6k_w32(W, (p + soff + 0u) * 4u), sr1 = q6k_w32(W, (p + soff + 1u) * 4u), sr2 = q6k_w32(W, (p + soff + 2u) * 4u);
                uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;
                uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;
                uint32_t dw = q6k_w32(W, (p + 52u) * 4u);
                float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u));
                sc0 >>= ssh; sc1 >>= ssh;
                float f0 = d * (float)((int)(sc0 << 24) >> 24);
                float f1 = d * (float)((int)(sc0 << 8) >> 24);
                float f2 = d * (float)((int)(sc1 << 24) >> 24);
                float f3 = d * (float)((int)(sc1 << 8) >> 24);
                uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u);
                float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3));
                uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u);
                float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3));
                uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u);
                float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3));
                uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u);
                float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3));
                a0 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) +
                      (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3));
                float u0 = (((float)(int)((v0_0 >> 0u) & 63u) * y0_0 + (float)(int)((v0_0 >> 8u) & 63u) * y0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * y0_2 + (float)(int)((v0_0 >> 24u) & 63u) * y0_3));
                float u1 = (((float)(int)((v1_0 >> 0u) & 63u) * y1_0 + (float)(int)((v1_0 >> 8u) & 63u) * y1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * y1_2 + (float)(int)((v1_0 >> 24u) & 63u) * y1_3));
                float u2 = (((float)(int)((v2_0 >> 0u) & 63u) * y2_0 + (float)(int)((v2_0 >> 8u) & 63u) * y2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * y2_2 + (float)(int)((v2_0 >> 24u) & 63u) * y2_3));
                float u3 = (((float)(int)((v3_0 >> 0u) & 63u) * y3_0 + (float)(int)((v3_0 >> 8u) & 63u) * y3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * y3_2 + (float)(int)((v3_0 >> 24u) & 63u) * y3_3));
                sa0 += (f0 * (u0 - 32.0f * sy0) + f1 * (u1 - 32.0f * sy1)) +
                       (f2 * (u2 - 32.0f * sy2) + f3 * (u3 - 32.0f * sy3));
            }
            {
                uint32_t blk = o1 + bo;
                uint32_t p = blk >> 2;
                uint32_t odd = (blk & 2u) != 0u;
                uint32_t qar0 = q6k_w32(W, (p + aoff + 0u) * 4u), qar1 = q6k_w32(W, (p + aoff + 1u) * 4u);
                uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;
                uint32_t qbr0 = q6k_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = q6k_w32(W, (p + aoff + 8u + 1u) * 4u);
                uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;
                uint32_t qhr0 = q6k_w32(W, (p + hoff + 0u) * 4u), qhr1 = q6k_w32(W, (p + hoff + 1u) * 4u);
                uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;
                uint32_t sr0 = q6k_w32(W, (p + soff + 0u) * 4u), sr1 = q6k_w32(W, (p + soff + 1u) * 4u), sr2 = q6k_w32(W, (p + soff + 2u) * 4u);
                uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;
                uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;
                uint32_t dw = q6k_w32(W, (p + 52u) * 4u);
                float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u));
                sc0 >>= ssh; sc1 >>= ssh;
                float f0 = d * (float)((int)(sc0 << 24) >> 24);
                float f1 = d * (float)((int)(sc0 << 8) >> 24);
                float f2 = d * (float)((int)(sc1 << 24) >> 24);
                float f3 = d * (float)((int)(sc1 << 8) >> 24);
                uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u);
                float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3));
                uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u);
                float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3));
                uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u);
                float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3));
                uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u);
                float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3));
                a1 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) +
                      (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3));
                float u0 = (((float)(int)((v0_0 >> 0u) & 63u) * y0_0 + (float)(int)((v0_0 >> 8u) & 63u) * y0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * y0_2 + (float)(int)((v0_0 >> 24u) & 63u) * y0_3));
                float u1 = (((float)(int)((v1_0 >> 0u) & 63u) * y1_0 + (float)(int)((v1_0 >> 8u) & 63u) * y1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * y1_2 + (float)(int)((v1_0 >> 24u) & 63u) * y1_3));
                float u2 = (((float)(int)((v2_0 >> 0u) & 63u) * y2_0 + (float)(int)((v2_0 >> 8u) & 63u) * y2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * y2_2 + (float)(int)((v2_0 >> 24u) & 63u) * y2_3));
                float u3 = (((float)(int)((v3_0 >> 0u) & 63u) * y3_0 + (float)(int)((v3_0 >> 8u) & 63u) * y3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * y3_2 + (float)(int)((v3_0 >> 24u) & 63u) * y3_3));
                sa1 += (f0 * (u0 - 32.0f * sy0) + f1 * (u1 - 32.0f * sy1)) +
                       (f2 * (u2 - 32.0f * sy2) + f3 * (u3 - 32.0f * sy3));
            }
            {
                uint32_t blk = o2 + bo;
                uint32_t p = blk >> 2;
                uint32_t odd = (blk & 2u) != 0u;
                uint32_t qar0 = q6k_w32(W, (p + aoff + 0u) * 4u), qar1 = q6k_w32(W, (p + aoff + 1u) * 4u);
                uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;
                uint32_t qbr0 = q6k_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = q6k_w32(W, (p + aoff + 8u + 1u) * 4u);
                uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;
                uint32_t qhr0 = q6k_w32(W, (p + hoff + 0u) * 4u), qhr1 = q6k_w32(W, (p + hoff + 1u) * 4u);
                uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;
                uint32_t sr0 = q6k_w32(W, (p + soff + 0u) * 4u), sr1 = q6k_w32(W, (p + soff + 1u) * 4u), sr2 = q6k_w32(W, (p + soff + 2u) * 4u);
                uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;
                uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;
                uint32_t dw = q6k_w32(W, (p + 52u) * 4u);
                float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u));
                sc0 >>= ssh; sc1 >>= ssh;
                float f0 = d * (float)((int)(sc0 << 24) >> 24);
                float f1 = d * (float)((int)(sc0 << 8) >> 24);
                float f2 = d * (float)((int)(sc1 << 24) >> 24);
                float f3 = d * (float)((int)(sc1 << 8) >> 24);
                uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u);
                float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3));
                uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u);
                float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3));
                uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u);
                float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3));
                uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u);
                float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3));
                a2 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) +
                      (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3));
                float u0 = (((float)(int)((v0_0 >> 0u) & 63u) * y0_0 + (float)(int)((v0_0 >> 8u) & 63u) * y0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * y0_2 + (float)(int)((v0_0 >> 24u) & 63u) * y0_3));
                float u1 = (((float)(int)((v1_0 >> 0u) & 63u) * y1_0 + (float)(int)((v1_0 >> 8u) & 63u) * y1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * y1_2 + (float)(int)((v1_0 >> 24u) & 63u) * y1_3));
                float u2 = (((float)(int)((v2_0 >> 0u) & 63u) * y2_0 + (float)(int)((v2_0 >> 8u) & 63u) * y2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * y2_2 + (float)(int)((v2_0 >> 24u) & 63u) * y2_3));
                float u3 = (((float)(int)((v3_0 >> 0u) & 63u) * y3_0 + (float)(int)((v3_0 >> 8u) & 63u) * y3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * y3_2 + (float)(int)((v3_0 >> 24u) & 63u) * y3_3));
                sa2 += (f0 * (u0 - 32.0f * sy0) + f1 * (u1 - 32.0f * sy1)) +
                       (f2 * (u2 - 32.0f * sy2) + f3 * (u3 - 32.0f * sy3));
            }
            {
                uint32_t blk = o3 + bo;
                uint32_t p = blk >> 2;
                uint32_t odd = (blk & 2u) != 0u;
                uint32_t qar0 = q6k_w32(W, (p + aoff + 0u) * 4u), qar1 = q6k_w32(W, (p + aoff + 1u) * 4u);
                uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;
                uint32_t qbr0 = q6k_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = q6k_w32(W, (p + aoff + 8u + 1u) * 4u);
                uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;
                uint32_t qhr0 = q6k_w32(W, (p + hoff + 0u) * 4u), qhr1 = q6k_w32(W, (p + hoff + 1u) * 4u);
                uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;
                uint32_t sr0 = q6k_w32(W, (p + soff + 0u) * 4u), sr1 = q6k_w32(W, (p + soff + 1u) * 4u), sr2 = q6k_w32(W, (p + soff + 2u) * 4u);
                uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;
                uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;
                uint32_t dw = q6k_w32(W, (p + 52u) * 4u);
                float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u));
                sc0 >>= ssh; sc1 >>= ssh;
                float f0 = d * (float)((int)(sc0 << 24) >> 24);
                float f1 = d * (float)((int)(sc0 << 8) >> 24);
                float f2 = d * (float)((int)(sc1 << 24) >> 24);
                float f3 = d * (float)((int)(sc1 << 8) >> 24);
                uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u);
                float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3));
                uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u);
                float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3));
                uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u);
                float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3));
                uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u);
                float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3));
                a3 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) +
                      (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3));
                float u0 = (((float)(int)((v0_0 >> 0u) & 63u) * y0_0 + (float)(int)((v0_0 >> 8u) & 63u) * y0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * y0_2 + (float)(int)((v0_0 >> 24u) & 63u) * y0_3));
                float u1 = (((float)(int)((v1_0 >> 0u) & 63u) * y1_0 + (float)(int)((v1_0 >> 8u) & 63u) * y1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * y1_2 + (float)(int)((v1_0 >> 24u) & 63u) * y1_3));
                float u2 = (((float)(int)((v2_0 >> 0u) & 63u) * y2_0 + (float)(int)((v2_0 >> 8u) & 63u) * y2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * y2_2 + (float)(int)((v2_0 >> 24u) & 63u) * y2_3));
                float u3 = (((float)(int)((v3_0 >> 0u) & 63u) * y3_0 + (float)(int)((v3_0 >> 8u) & 63u) * y3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * y3_2 + (float)(int)((v3_0 >> 24u) & 63u) * y3_3));
                sa3 += (f0 * (u0 - 32.0f * sy0) + f1 * (u1 - 32.0f * sy1)) +
                       (f2 * (u2 - 32.0f * sy2) + f3 * (u3 - 32.0f * sy3));
            }
            xo += 256u;
            bo += 210u;
        }
        red[li * 4u + 0u] = a0;
        red[li * 4u + 1u] = a1;
        red[li * 4u + 2u] = a2;
        red[li * 4u + 3u] = a3;
        red[256u + li * 4u + 0u] = sa0;
        red[256u + li * 4u + 1u] = sa1;
        red[256u + li * 4u + 2u] = sa2;
        red[256u + li * 4u + 3u] = sa3;
        __syncthreads();
        uint32_t pr = lane & 3u;
        uint32_t pb = (li - pr) * 4u + pr;
        float ps0 = ((red[pb + 0u] + red[pb + 4u]) + (red[pb + 8u] + red[pb + 12u]));
        red[li * 4u + pr] = ps0;
        float ps1 = ((red[256u + pb + 0u] + red[256u + pb + 4u]) + (red[256u + pb + 8u] + red[256u + pb + 12u]));
        red[256u + li * 4u + pr] = ps1;
        __syncthreads();
        if (lane < 4u) {
            uint32_t sb = li * 4u + lane;
            float pg0 = ((red[sb + 0u] + red[sb + 16u]) + (red[sb + 32u] + red[sb + 48u]));
            red[sb] = pg0;
            float pg1 = ((red[256u + sb + 0u] + red[256u + sb + 16u]) + (red[256u + sb + 32u] + red[256u + sb + 48u]));
            red[256u + sb] = pg1;
        }
        __syncthreads();
        if (seg == 0u && lane < 4u) {
            uint32_t row = rb + lane;
            if (row < n) {
                uint32_t sb = li * 4u + lane;
                y[row] = ((red[sb + 0u] + red[sb + 64u]) + (red[sb + 128u] + red[sb + 192u]));
                y[n + row] = ((red[256u + sb + 0u] + red[256u + sb + 64u]) + (red[256u + sb + 128u] + red[256u + sb + 192u]));
            }
        }
        __syncthreads();
    }
}
/* Three-matrix fused Q6_K GEMV (q6k_gemv3.comp): q/k/v (or gate/up/down)
 * against one x in a single launch.  One 64-thread workgroup owns 4 rows
 * of ONE matrix (4 groups of 16 lanes split the super-blocks by seg);
 * the workgroup id picks the matrix, null weights contribute zero groups.
 * The body is a macro so all three branches keep the kernel-parameter
 * pointer provenance (the byte-offset SSBO model binds W0/W1/W2 directly).
 * The per-lane FP op order matches the .comp exactly (no FMA contraction),
 * so greedy decode ids stay bit-identical to the generate.c image. */
#define Q6K_GEMV3_BODY(W, Y, N, BASE)                                          \
    do {                                                                        \
        uint32_t n = (N);                                                       \
        uint32_t base = (BASE);                                                 \
        if (base < n) {                                                         \
            uint32_t last = n - 1u;                                             \
            uint32_t rb = base;                                                 \
            uint32_t b0 = seg * unb / 4u;                                       \
            uint32_t b1 = (seg + 1u) * unb / 4u;                                \
            uint32_t U = unb * 210u;                                            \
            uint32_t ob = rb * U;                                               \
            uint32_t oL = last * U;                                             \
            uint32_t o0 = ob + 0u * U < oL ? ob + 0u * U : oL;                  \
            float a0 = 0.0f;                                                    \
            uint32_t o1 = ob + 1u * U < oL ? ob + 1u * U : oL;                  \
            float a1 = 0.0f;                                                    \
            uint32_t o2 = ob + 2u * U < oL ? ob + 2u * U : oL;                  \
            float a2 = 0.0f;                                                    \
            uint32_t o3 = ob + 3u * U < oL ? ob + 3u * U : oL;                  \
            float a3 = 0.0f;                                                    \
            uint32_t xo = xbase + b0 * 256u;                                    \
            uint32_t bo = b0 * 210u;                                            \
            for (uint32_t b = b0; b < b1; b++) {                                \
                float x0_0 = x[xo + 0u], x0_1 = x[xo + 1u], x0_2 = x[xo + 2u], x0_3 = x[xo + 3u]; \
                float sx0 = ((x0_0 + x0_1) + (x0_2 + x0_3));                    \
                float x1_0 = x[xo + 32u], x1_1 = x[xo + 33u], x1_2 = x[xo + 34u], x1_3 = x[xo + 35u]; \
                float sx1 = ((x1_0 + x1_1) + (x1_2 + x1_3));                    \
                float x2_0 = x[xo + 64u], x2_1 = x[xo + 65u], x2_2 = x[xo + 66u], x2_3 = x[xo + 67u]; \
                float sx2 = ((x2_0 + x2_1) + (x2_2 + x2_3));                    \
                float x3_0 = x[xo + 96u], x3_1 = x[xo + 97u], x3_2 = x[xo + 98u], x3_3 = x[xo + 99u]; \
                float sx3 = ((x3_0 + x3_1) + (x3_2 + x3_3));                    \
                {                                                               \
                    uint32_t blk = o0 + bo;                                     \
                    uint32_t p = blk >> 2;                                      \
                    uint32_t odd = (blk & 2u) != 0u;                            \
                    uint32_t qar0 = q6k_w32(W, (p + aoff + 0u) * 4u), qar1 = q6k_w32(W, (p + aoff + 1u) * 4u); \
                    uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;    \
                    uint32_t qbr0 = q6k_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = q6k_w32(W, (p + aoff + 8u + 1u) * 4u); \
                    uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;    \
                    uint32_t qhr0 = q6k_w32(W, (p + hoff + 0u) * 4u), qhr1 = q6k_w32(W, (p + hoff + 1u) * 4u); \
                    uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;    \
                    uint32_t sr0 = q6k_w32(W, (p + soff + 0u) * 4u), sr1 = q6k_w32(W, (p + soff + 1u) * 4u), sr2 = q6k_w32(W, (p + soff + 2u) * 4u); \
                    uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;       \
                    uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;       \
                    uint32_t dw = q6k_w32(W, (p + 52u) * 4u);                   \
                    float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u)); \
                    sc0 >>= ssh; sc1 >>= ssh;                                   \
                    float f0 = d * (float)((int)(sc0 << 24) >> 24);             \
                    float f1 = d * (float)((int)(sc0 << 8) >> 24);              \
                    float f2 = d * (float)((int)(sc1 << 24) >> 24);             \
                    float f3 = d * (float)((int)(sc1 << 8) >> 24);              \
                    uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u); \
                    float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3)); \
                    uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u); \
                    float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3)); \
                    uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u); \
                    float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3)); \
                    uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u); \
                    float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3)); \
                    a0 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) + \
                          (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3)); \
                }                                                               \
                {                                                               \
                    uint32_t blk = o1 + bo;                                     \
                    uint32_t p = blk >> 2;                                      \
                    uint32_t odd = (blk & 2u) != 0u;                            \
                    uint32_t qar0 = q6k_w32(W, (p + aoff + 0u) * 4u), qar1 = q6k_w32(W, (p + aoff + 1u) * 4u); \
                    uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;    \
                    uint32_t qbr0 = q6k_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = q6k_w32(W, (p + aoff + 8u + 1u) * 4u); \
                    uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;    \
                    uint32_t qhr0 = q6k_w32(W, (p + hoff + 0u) * 4u), qhr1 = q6k_w32(W, (p + hoff + 1u) * 4u); \
                    uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;    \
                    uint32_t sr0 = q6k_w32(W, (p + soff + 0u) * 4u), sr1 = q6k_w32(W, (p + soff + 1u) * 4u), sr2 = q6k_w32(W, (p + soff + 2u) * 4u); \
                    uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;       \
                    uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;       \
                    uint32_t dw = q6k_w32(W, (p + 52u) * 4u);                   \
                    float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u)); \
                    sc0 >>= ssh; sc1 >>= ssh;                                   \
                    float f0 = d * (float)((int)(sc0 << 24) >> 24);             \
                    float f1 = d * (float)((int)(sc0 << 8) >> 24);              \
                    float f2 = d * (float)((int)(sc1 << 24) >> 24);             \
                    float f3 = d * (float)((int)(sc1 << 8) >> 24);              \
                    uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u); \
                    float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3)); \
                    uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u); \
                    float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3)); \
                    uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u); \
                    float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3)); \
                    uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u); \
                    float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3)); \
                    a1 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) + \
                          (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3)); \
                }                                                               \
                {                                                               \
                    uint32_t blk = o2 + bo;                                     \
                    uint32_t p = blk >> 2;                                      \
                    uint32_t odd = (blk & 2u) != 0u;                            \
                    uint32_t qar0 = q6k_w32(W, (p + aoff + 0u) * 4u), qar1 = q6k_w32(W, (p + aoff + 1u) * 4u); \
                    uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;    \
                    uint32_t qbr0 = q6k_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = q6k_w32(W, (p + aoff + 8u + 1u) * 4u); \
                    uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;    \
                    uint32_t qhr0 = q6k_w32(W, (p + hoff + 0u) * 4u), qhr1 = q6k_w32(W, (p + hoff + 1u) * 4u); \
                    uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;    \
                    uint32_t sr0 = q6k_w32(W, (p + soff + 0u) * 4u), sr1 = q6k_w32(W, (p + soff + 1u) * 4u), sr2 = q6k_w32(W, (p + soff + 2u) * 4u); \
                    uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;       \
                    uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;       \
                    uint32_t dw = q6k_w32(W, (p + 52u) * 4u);                   \
                    float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u)); \
                    sc0 >>= ssh; sc1 >>= ssh;                                   \
                    float f0 = d * (float)((int)(sc0 << 24) >> 24);             \
                    float f1 = d * (float)((int)(sc0 << 8) >> 24);              \
                    float f2 = d * (float)((int)(sc1 << 24) >> 24);             \
                    float f3 = d * (float)((int)(sc1 << 8) >> 24);              \
                    uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u); \
                    float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3)); \
                    uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u); \
                    float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3)); \
                    uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u); \
                    float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3)); \
                    uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u); \
                    float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3)); \
                    a2 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) + \
                          (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3)); \
                }                                                               \
                {                                                               \
                    uint32_t blk = o3 + bo;                                     \
                    uint32_t p = blk >> 2;                                      \
                    uint32_t odd = (blk & 2u) != 0u;                            \
                    uint32_t qar0 = q6k_w32(W, (p + aoff + 0u) * 4u), qar1 = q6k_w32(W, (p + aoff + 1u) * 4u); \
                    uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;    \
                    uint32_t qbr0 = q6k_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = q6k_w32(W, (p + aoff + 8u + 1u) * 4u); \
                    uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;    \
                    uint32_t qhr0 = q6k_w32(W, (p + hoff + 0u) * 4u), qhr1 = q6k_w32(W, (p + hoff + 1u) * 4u); \
                    uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;    \
                    uint32_t sr0 = q6k_w32(W, (p + soff + 0u) * 4u), sr1 = q6k_w32(W, (p + soff + 1u) * 4u), sr2 = q6k_w32(W, (p + soff + 2u) * 4u); \
                    uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;       \
                    uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;       \
                    uint32_t dw = q6k_w32(W, (p + 52u) * 4u);                   \
                    float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u)); \
                    sc0 >>= ssh; sc1 >>= ssh;                                   \
                    float f0 = d * (float)((int)(sc0 << 24) >> 24);             \
                    float f1 = d * (float)((int)(sc0 << 8) >> 24);              \
                    float f2 = d * (float)((int)(sc1 << 24) >> 24);             \
                    float f3 = d * (float)((int)(sc1 << 8) >> 24);              \
                    uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u); \
                    float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3)); \
                    uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u); \
                    float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3)); \
                    uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u); \
                    float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3)); \
                    uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u); \
                    float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3)); \
                    a3 += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) + \
                          (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3)); \
                }                                                               \
                xo += 256u;                                                     \
                bo += 210u;                                                     \
            }                                                                   \
            red[li * 4u + 0u] = a0;                                             \
            red[li * 4u + 1u] = a1;                                             \
            red[li * 4u + 2u] = a2;                                             \
            red[li * 4u + 3u] = a3;                                             \
            __syncthreads();                                                    \
            uint32_t pr = lane & 3u;                                            \
            uint32_t pb = (li - pr) * 4u + pr;                                  \
            float ps = ((red[pb + 0u] + red[pb + 4u]) + (red[pb + 8u] + red[pb + 12u])); \
            red[li * 4u + pr] = ps;                                             \
            __syncthreads();                                                    \
            if (lane < 4u) {                                                    \
                uint32_t sb = li * 4u + lane;                                   \
                float pg = ((red[sb + 0u] + red[sb + 16u]) + (red[sb + 32u] + red[sb + 48u])); \
                red[sb] = pg;                                                   \
            }                                                                   \
            __syncthreads();                                                    \
            if (seg == 0u && lane < 4u) {                                       \
                uint32_t row = rb + lane;                                       \
                if (row < n) {                                                  \
                    uint32_t sb = li * 4u + lane;                               \
                    Y[row] = ((red[sb + 0u] + red[sb + 64u]) + (red[sb + 128u] + red[sb + 192u])); \
                }                                                               \
            }                                                                   \
            __syncthreads();                                                    \
        }                                                                       \
    } while (0)

// q8b_rows_per_group 4 N0 N1 N2
__global__ void __launch_bounds__(64) q6k_gemv3(const uint8_t *W0, float *y0, int N0,
                          const uint8_t *W1, float *y1, int N1,
                          const uint8_t *W2, float *y2, int N2,
                          const float *x, int K)
{
    __shared__ float red[256];    /* 4 floats/thread, one 64-thread slice */
    uint32_t li = threadIdx.x;
    uint32_t lane = li & 15u;
    uint32_t grp = li >> 4;
    uint32_t seg = grp & 3u;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t g = lane >> 3;
    uint32_t l0 = (lane & 7u) * 4u;
    uint32_t xbase = g * 128u + l0;
    uint32_t aoff = g * 16u + (lane & 7u);
    uint32_t hoff = 32u + g * 8u + (lane & 7u);
    uint32_t soff = 48u + g * 2u;
    uint32_t ssh = (l0 >> 4) * 8u;
    uint32_t rowsA = W0 ? (uint32_t)N0 : 0u;
    uint32_t rowsB = W1 ? (uint32_t)N1 : 0u;
    uint32_t rowsC = W2 ? (uint32_t)N2 : 0u;
    uint32_t grpA = (rowsA + 3u) / 4u;
    uint32_t grpB = (rowsB + 3u) / 4u;
    uint32_t gid = blockIdx.x;
    if (gid < grpA) {
        Q6K_GEMV3_BODY(W0, y0, rowsA, gid * 4u);
    } else if (gid < grpA + grpB) {
        Q6K_GEMV3_BODY(W1, y1, rowsB, (gid - grpA) * 4u);
    } else {
        Q6K_GEMV3_BODY(W2, y2, rowsC, (gid - grpA - grpB) * 4u);
    }
}

/* Three-column Q6_K GEMV (q6k_gemvc3.comp): x holds three K-float columns
 * back to back, y receives y[row], y[n+row] and y[2*n+row].  One 64-thread
 * workgroup owns 32 rows (4 groups of 16 lanes x 8 rows, each group walks
 * the whole K range, no super-block split); three accumulator banks share
 * each 6-bit quant decode.  The per-lane FP op order matches the .comp
 * exactly (no FMA contraction), so greedy ids stay bit-identical. */
#define Q6K_C3_ROW(O, A, SA, S2A)                                             \
    {                                                                         \
        uint32_t blk = O + bo;                                                \
        uint32_t p = blk >> 2;                                                \
        uint32_t odd = (blk & 2u) != 0u;                                      \
        uint32_t qar0 = q6k_w32(W, (p + aoff + 0u) * 4u), qar1 = q6k_w32(W, (p + aoff + 1u) * 4u); \
        uint32_t qa0 = odd ? (qar0 >> 16) | (qar1 << 16) : qar0;              \
        uint32_t qbr0 = q6k_w32(W, (p + aoff + 8u + 0u) * 4u), qbr1 = q6k_w32(W, (p + aoff + 8u + 1u) * 4u); \
        uint32_t qb0 = odd ? (qbr0 >> 16) | (qbr1 << 16) : qbr0;              \
        uint32_t qhr0 = q6k_w32(W, (p + hoff + 0u) * 4u), qhr1 = q6k_w32(W, (p + hoff + 1u) * 4u); \
        uint32_t qh0 = odd ? (qhr0 >> 16) | (qhr1 << 16) : qhr0;              \
        uint32_t sr0 = q6k_w32(W, (p + soff + 0u) * 4u), sr1 = q6k_w32(W, (p + soff + 1u) * 4u), sr2 = q6k_w32(W, (p + soff + 2u) * 4u); \
        uint32_t sc0 = odd ? (sr0 >> 16) | (sr1 << 16) : sr0;                 \
        uint32_t sc1 = odd ? (sr1 >> 16) | (sr2 << 16) : sr1;                 \
        uint32_t dw = q6k_w32(W, (p + 52u) * 4u);                             \
        float d = qk_h2f((uint16_t)(odd ? dw >> 16 : dw & 65535u));           \
        sc0 >>= ssh; sc1 >>= ssh;                                             \
        float f0 = d * (float)((int)(sc0 << 24) >> 24);                       \
        float f1 = d * (float)((int)(sc0 << 8) >> 24);                        \
        float f2 = d * (float)((int)(sc1 << 24) >> 24);                       \
        float f3 = d * (float)((int)(sc1 << 8) >> 24);                        \
        uint32_t v0_0 = ((qa0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 0u) << 4) & 0x30303030u); \
        float t0 = (((float)(int)((v0_0 >> 0u) & 63u) * x0_0 + (float)(int)((v0_0 >> 8u) & 63u) * x0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * x0_2 + (float)(int)((v0_0 >> 24u) & 63u) * x0_3)); \
        uint32_t v1_0 = ((qb0 >> 0u) & 0x0f0f0f0fu) | (((qh0 >> 2u) << 4) & 0x30303030u); \
        float t1 = (((float)(int)((v1_0 >> 0u) & 63u) * x1_0 + (float)(int)((v1_0 >> 8u) & 63u) * x1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * x1_2 + (float)(int)((v1_0 >> 24u) & 63u) * x1_3)); \
        uint32_t v2_0 = ((qa0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 4u) << 4) & 0x30303030u); \
        float t2 = (((float)(int)((v2_0 >> 0u) & 63u) * x2_0 + (float)(int)((v2_0 >> 8u) & 63u) * x2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * x2_2 + (float)(int)((v2_0 >> 24u) & 63u) * x2_3)); \
        uint32_t v3_0 = ((qb0 >> 4u) & 0x0f0f0f0fu) | (((qh0 >> 6u) << 4) & 0x30303030u); \
        float t3 = (((float)(int)((v3_0 >> 0u) & 63u) * x3_0 + (float)(int)((v3_0 >> 8u) & 63u) * x3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * x3_2 + (float)(int)((v3_0 >> 24u) & 63u) * x3_3)); \
        A += (f0 * (t0 - 32.0f * sx0) + f1 * (t1 - 32.0f * sx1)) +            \
             (f2 * (t2 - 32.0f * sx2) + f3 * (t3 - 32.0f * sx3));             \
        float u0 = (((float)(int)((v0_0 >> 0u) & 63u) * y0_0 + (float)(int)((v0_0 >> 8u) & 63u) * y0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * y0_2 + (float)(int)((v0_0 >> 24u) & 63u) * y0_3)); \
        float u1 = (((float)(int)((v1_0 >> 0u) & 63u) * y1_0 + (float)(int)((v1_0 >> 8u) & 63u) * y1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * y1_2 + (float)(int)((v1_0 >> 24u) & 63u) * y1_3)); \
        float u2 = (((float)(int)((v2_0 >> 0u) & 63u) * y2_0 + (float)(int)((v2_0 >> 8u) & 63u) * y2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * y2_2 + (float)(int)((v2_0 >> 24u) & 63u) * y2_3)); \
        float u3 = (((float)(int)((v3_0 >> 0u) & 63u) * y3_0 + (float)(int)((v3_0 >> 8u) & 63u) * y3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * y3_2 + (float)(int)((v3_0 >> 24u) & 63u) * y3_3)); \
        SA += (f0 * (u0 - 32.0f * sy0) + f1 * (u1 - 32.0f * sy1)) +           \
              (f2 * (u2 - 32.0f * sy2) + f3 * (u3 - 32.0f * sy3));            \
        float w2_0 = (((float)(int)((v0_0 >> 0u) & 63u) * y2_0_0 + (float)(int)((v0_0 >> 8u) & 63u) * y2_0_1) + ((float)(int)((v0_0 >> 16u) & 63u) * y2_0_2 + (float)(int)((v0_0 >> 24u) & 63u) * y2_0_3)); \
        float w2_1 = (((float)(int)((v1_0 >> 0u) & 63u) * y2_1_0 + (float)(int)((v1_0 >> 8u) & 63u) * y2_1_1) + ((float)(int)((v1_0 >> 16u) & 63u) * y2_1_2 + (float)(int)((v1_0 >> 24u) & 63u) * y2_1_3)); \
        float w2_2 = (((float)(int)((v2_0 >> 0u) & 63u) * y2_2_0 + (float)(int)((v2_0 >> 8u) & 63u) * y2_2_1) + ((float)(int)((v2_0 >> 16u) & 63u) * y2_2_2 + (float)(int)((v2_0 >> 24u) & 63u) * y2_2_3)); \
        float w2_3 = (((float)(int)((v3_0 >> 0u) & 63u) * y2_3_0 + (float)(int)((v3_0 >> 8u) & 63u) * y2_3_1) + ((float)(int)((v3_0 >> 16u) & 63u) * y2_3_2 + (float)(int)((v3_0 >> 24u) & 63u) * y2_3_3)); \
        S2A += (f0 * (w2_0 - 32.0f * s2_0) + f1 * (w2_1 - 32.0f * s2_1)) +    \
               (f2 * (w2_2 - 32.0f * s2_2) + f3 * (w2_3 - 32.0f * s2_3));     \
    }

// q8b_rows_per_group 32 N
__global__ void __launch_bounds__(64) q6k_gemvc3(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    __shared__ float red[1536];   /* three 512-float banks, one 64-thread slice */
    uint32_t li = threadIdx.x;
    uint32_t lane = li & 15u;
    uint32_t grp = (li >> 4) & 3u;
    uint32_t slice = li >> 6;
    uint32_t S = blockDim.x >> 6;
    uint32_t unb = (uint32_t)K / 256u;
    uint32_t groups = gridDim.x;
    uint32_t g = lane >> 3;
    uint32_t l0 = (lane & 7u) * 4u;
    uint32_t xbase = g * 128u + l0;
    uint32_t aoff = g * 16u + (lane & 7u);
    uint32_t hoff = 32u + g * 8u + (lane & 7u);
    uint32_t soff = 48u + g * 2u;
    uint32_t ssh = (l0 >> 4) * 8u;
    uint32_t n = (uint32_t)N;
    uint32_t last = n - 1u;
    for (uint32_t base = blockIdx.x * (S * 32u); base < n;
         base += groups * (S * 32u)) {
        uint32_t rb = base + slice * 32u + grp * 8u;
        uint32_t U = unb * 210u;
        uint32_t ob = rb * U;
        uint32_t oL = last * U;
        uint32_t o0 = ob + 0u * U < oL ? ob + 0u * U : oL;
        float a0 = 0.0f, sa0 = 0.0f, s2a0 = 0.0f;
        uint32_t o1 = ob + 1u * U < oL ? ob + 1u * U : oL;
        float a1 = 0.0f, sa1 = 0.0f, s2a1 = 0.0f;
        uint32_t o2 = ob + 2u * U < oL ? ob + 2u * U : oL;
        float a2 = 0.0f, sa2 = 0.0f, s2a2 = 0.0f;
        uint32_t o3 = ob + 3u * U < oL ? ob + 3u * U : oL;
        float a3 = 0.0f, sa3 = 0.0f, s2a3 = 0.0f;
        uint32_t o4 = ob + 4u * U < oL ? ob + 4u * U : oL;
        float a4 = 0.0f, sa4 = 0.0f, s2a4 = 0.0f;
        uint32_t o5 = ob + 5u * U < oL ? ob + 5u * U : oL;
        float a5 = 0.0f, sa5 = 0.0f, s2a5 = 0.0f;
        uint32_t o6 = ob + 6u * U < oL ? ob + 6u * U : oL;
        float a6 = 0.0f, sa6 = 0.0f, s2a6 = 0.0f;
        uint32_t o7 = ob + 7u * U < oL ? ob + 7u * U : oL;
        float a7 = 0.0f, sa7 = 0.0f, s2a7 = 0.0f;
        uint32_t xo = xbase;
        uint32_t bo = 0u;
        for (uint32_t b = 0u; b < unb; b++) {
            float x0_0 = x[xo + 0u], x0_1 = x[xo + 1u], x0_2 = x[xo + 2u], x0_3 = x[xo + 3u];
            float sx0 = ((x0_0 + x0_1) + (x0_2 + x0_3));
            float x1_0 = x[xo + 32u], x1_1 = x[xo + 33u], x1_2 = x[xo + 34u], x1_3 = x[xo + 35u];
            float sx1 = ((x1_0 + x1_1) + (x1_2 + x1_3));
            float x2_0 = x[xo + 64u], x2_1 = x[xo + 65u], x2_2 = x[xo + 66u], x2_3 = x[xo + 67u];
            float sx2 = ((x2_0 + x2_1) + (x2_2 + x2_3));
            float x3_0 = x[xo + 96u], x3_1 = x[xo + 97u], x3_2 = x[xo + 98u], x3_3 = x[xo + 99u];
            float sx3 = ((x3_0 + x3_1) + (x3_2 + x3_3));
            uint32_t xo2 = xo + unb * 256u;
            float y0_0 = x[xo2 + 0u], y0_1 = x[xo2 + 1u], y0_2 = x[xo2 + 2u], y0_3 = x[xo2 + 3u];
            float sy0 = ((y0_0 + y0_1) + (y0_2 + y0_3));
            float y1_0 = x[xo2 + 32u], y1_1 = x[xo2 + 33u], y1_2 = x[xo2 + 34u], y1_3 = x[xo2 + 35u];
            float sy1 = ((y1_0 + y1_1) + (y1_2 + y1_3));
            float y2_0 = x[xo2 + 64u], y2_1 = x[xo2 + 65u], y2_2 = x[xo2 + 66u], y2_3 = x[xo2 + 67u];
            float sy2 = ((y2_0 + y2_1) + (y2_2 + y2_3));
            float y3_0 = x[xo2 + 96u], y3_1 = x[xo2 + 97u], y3_2 = x[xo2 + 98u], y3_3 = x[xo2 + 99u];
            float sy3 = ((y3_0 + y3_1) + (y3_2 + y3_3));
            uint32_t xo3 = xo + 2u * unb * 256u;
            float y2_0_0 = x[xo3 + 0u], y2_0_1 = x[xo3 + 1u], y2_0_2 = x[xo3 + 2u], y2_0_3 = x[xo3 + 3u];
            float s2_0 = ((y2_0_0 + y2_0_1) + (y2_0_2 + y2_0_3));
            float y2_1_0 = x[xo3 + 32u], y2_1_1 = x[xo3 + 33u], y2_1_2 = x[xo3 + 34u], y2_1_3 = x[xo3 + 35u];
            float s2_1 = ((y2_1_0 + y2_1_1) + (y2_1_2 + y2_1_3));
            float y2_2_0 = x[xo3 + 64u], y2_2_1 = x[xo3 + 65u], y2_2_2 = x[xo3 + 66u], y2_2_3 = x[xo3 + 67u];
            float s2_2 = ((y2_2_0 + y2_2_1) + (y2_2_2 + y2_2_3));
            float y2_3_0 = x[xo3 + 96u], y2_3_1 = x[xo3 + 97u], y2_3_2 = x[xo3 + 98u], y2_3_3 = x[xo3 + 99u];
            float s2_3 = ((y2_3_0 + y2_3_1) + (y2_3_2 + y2_3_3));
            Q6K_C3_ROW(o0, a0, sa0, s2a0)
            Q6K_C3_ROW(o1, a1, sa1, s2a1)
            Q6K_C3_ROW(o2, a2, sa2, s2a2)
            Q6K_C3_ROW(o3, a3, sa3, s2a3)
            Q6K_C3_ROW(o4, a4, sa4, s2a4)
            Q6K_C3_ROW(o5, a5, sa5, s2a5)
            Q6K_C3_ROW(o6, a6, sa6, s2a6)
            Q6K_C3_ROW(o7, a7, sa7, s2a7)
            xo += 256u;
            bo += 210u;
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
            uint32_t row = rb + lane;
            if (row < n) {
                uint32_t sb = li * 8u + lane;
                y[row] = (red[sb + 0u] + red[sb + 64u]);
                y[n + row] = (red[512u + sb + 0u] + red[512u + sb + 64u]);
                y[2u * n + row] = (red[1024u + sb + 0u] + red[1024u + sb + 64u]);
            }
        }
        __syncthreads();
    }
}
#undef Q6K_C3_ROW
#endif /* KUDACC_QC */

#if !defined(KUDACC_RV) && !defined(KUDACC_AMDGPU)
#ifndef KUDACC_QC
/* 212-byte padded layout (engine q6k_repack_pad): aligned word loads.
 * Omitted on QC: its presence makes the engine repack Q6_K to the padded
 * layout and bypass the cooperative q6k_gemv (the generate.c form). */
// v3d_grid_stride
__global__ void q6k_gemvw(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
#ifdef KUDACC_VK
    q6k_vk_gemv_body(W, x, y, N, K, 1);
#else
    int nb = K / 256;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x)
        y[i] = q6k_row_dot_w(W + (size_t)i * nb * 212, x, nb);
#endif
}
#endif /* !KUDACC_QC */
#endif
#else

__global__ void q6k_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    t6_run<32>(W, y, N, NULL, NULL, 0, NULL, NULL, 0, x, K, 0);
}

__global__ void q6k_gemvr(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    t6_run_at<32, true>(W, y, N, NULL, NULL, 0, NULL, NULL, 0, x, K, 1, 0);
}


__global__ void q6k_gemv3(const uint8_t *W0, float *y0, int N0,
                          const uint8_t *W1, float *y1, int N1,
                          const uint8_t *W2, float *y2, int N2,
                          const float *x, int K)
{
    t6_run<32>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, 0);
}

__global__ void q6k_gemv3r(const uint8_t *W0, float *y0, int N0,
                           const uint8_t *W1, float *y1, int N1,
                           const uint8_t *W2, float *y2, int N2,
                           const float *x, int K)
{
    t6_run<32>(W0, y0, N0, W1, y1, N1, W2, y2, N2, x, K, 1);
}

/* Batched prefill: x holds T columns of K floats, y receives T columns of N. */
__global__ void q6k_gemv2r(const uint8_t *W, const float *x, float *y,
                           int N, int K)
{
    t6_runT<8, 2>(W, y, N, x, K);
}

__global__ void q6k_gemvc3r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t6_runT<8, 3>(W, y, N, x, K);
}

__global__ void q6k_gemvc6r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t6_runT<5, 6>(W, y, N, x, K);
}

__global__ void q6k_gemvc7r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t6_runT<5, 7>(W, y, N, x, K);
}

__global__ void q6k_gemvc8r(const uint8_t *W, const float *x, float *y,
                            int N, int K)
{
    t6_runT<4, 8>(W, y, N, x, K);
}

#endif /* KUDACC_PORTABLE */

#endif

#ifdef __cplusplus
}
#endif
