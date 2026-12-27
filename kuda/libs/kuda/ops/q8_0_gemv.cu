/*
 * q8_0_gemv.cu - y = W * x with W in ggml Q8_0 blocks (34 B = 32 weights),
 * plus q8_0_row embedding row dequantization.
 *
 * CUDA assigns a warp to each row and the kudacc GLSL path uses the warp-32
 * reduction below.  KUDACC_PORTABLE selects the scalar row-dot variant that
 * kudacc compiles natively (--target spacemit.k3) to RV64GCV + Zfh.
 */
#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(KUDACC_PORTABLE) && !defined(KUDACC_VK)
__device__ static inline float q8_0_row_dot(const uint8_t *row, const float *x,
                                            int nb)
{
    float vsum[32];
    for (int l = 0; l < 32; l++)
        vsum[l] = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 34;
        float d = qk_h2f(qk_rd16(blk));
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *xb = x + (size_t)b * 32;
        for (int l = 0; l < 32; l++)
            vsum[l] += (d * (float)qs[l]) * xb[l];
    }
    float acc = 0.0f;
    for (int l = 0; l < 32; l++)
        acc += vsum[l];
    return acc;
}

// v3d_grid_stride
__global__ void q8_0_gemv(const uint8_t *W, const float *x, float *y,
                          int N, int K)
{
    int nb = K >> 5;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += gridDim.x * blockDim.x)
        y[i] = q8_0_row_dot(W + (size_t)i * (size_t)nb * 34, x, nb);
}

__global__ void q8_0_row(const uint8_t *W, float *y, int row, int K)
{
    int nb = K >> 5;
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb)
        return;
    const uint8_t *blk = W + ((size_t)row * (size_t)nb + (size_t)b) * 34;
    float d = qk_h2f(qk_rd16(blk));
    const int8_t *qs = (const int8_t *)(blk + 2);
    float *yb = y + (size_t)b * 32;
    for (int l = 0; l < 32; l++)
        yb[l] = d * (float)qs[l];
}
#else
__global__ void q8_0_gemv(const uint8_t *W, const float *x, float *y,
                         int N, int K)
{
    if (K <= 0 || K % 32)
        return;
    int nb = K / 32;
#ifdef __NVCC__
    int lane = threadIdx.x & 31;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int col = (lane & 7) * 4;
    if (warp >= N)
        return;
    const uint8_t *row = W + (size_t)warp * nb * 34;
    float sum = 0.0f;
    for (int b = lane / 8; b < nb; b += 4) {
        const uint8_t *block = row + (size_t)b * 34;
        /* The GGUF blocks and slices are only two-byte aligned. */
        const char2 *q = (const char2 *)(block + 2 + col);
        char2 a = q[0], c = q[1];
        float4 v = ((const float4 *)(x + b * 32 + col))[0];
        float dot = a.x * v.x + a.y * v.y + c.x * v.z + c.y * v.w;
        sum += qk_h2f_hw(qk_rd16(block)) * dot;
    }
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0)
        y[warp] = sum;
#elif defined(KUDA_SIM)
    /* The SIM descriptor invokes the entire launch once. */
    for (int r = 0; r < N; r++) {
        const uint8_t *row = W + (size_t)r * nb * 34;
        float sum = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *block = row + (size_t)b * 34;
            float d = qk_packed_h2f(qk_rd16(block));
            const int8_t *q = (const int8_t *)(block + 2);
            for (int col = 0; col < 32; col++)
                sum += (d * q[col]) * x[b * 32 + col];
        }
        y[r] = sum;
    }
#else
    /* Grid-stride warp-per-row path for kudacc, matching the N*32 launch
     * geometry in llm.c / packed_ops.c and gemv.cu's shuffle reduction. */
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int sub = lane >> 3;
    int col = (lane & 7) << 2;
    for (int r = warp; r < N; r += nw) {
        const uint8_t *row = W + (size_t)r * nb * 34;
        float sum = 0.0f;
        for (int b = sub; b < nb; b += 4) {
            const uint8_t *block = row + (size_t)b * 34;
            float d = qk_packed_h2f(qk_rd16(block));
            const int8_t *q = (const int8_t *)(block + 2 + col);
            const float *v = x + b * 32 + col;
            float dot = (float)q[0] * v[0] + (float)q[1] * v[1] +
                        (float)q[2] * v[2] + (float)q[3] * v[3];
            sum += d * dot;
        }
        for (int offset = 16; offset; offset >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        if (lane == 0)
            y[r] = sum;
    }
#endif
}

/* Embedding lookup, including a Q8_0 table shared with the output head. */
__global__ void q8_0_row(const uint8_t *W, float *y, int row, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K || K % 32)
        return;
    const uint8_t *block = W + ((size_t)row * (K / 32) + i / 32) * 34;
    const int8_t *q = (const int8_t *)(block + 2);
    float d = qk_packed_h2f(qk_rd16(block));
    y[i] = d * q[i % 32];
}
#endif

#ifdef __cplusplus
}
#endif
