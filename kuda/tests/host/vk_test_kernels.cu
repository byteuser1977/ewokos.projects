/*
 * vk_test_kernels.cu - CUDA test kernels compiled by kudacc --target vulkan
 * for the host Vulkan 1.1 runtime backend conformance & graph suite.
 */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

__global__ void vk_vec_add(const uint32_t *a, const uint32_t *b,
                           uint32_t *out, uint32_t n)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = a[i] + b[i];
}

__global__ void vk_opt_bias_scale(const float *x, const float *bias,
                                  float *y, float scale, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float b = (bias != (const float *)0) ? bias[i] : 0.0f;
        y[i] = (x[i] + b) * scale;
    }
}

__device__ __forceinline__ float vk_test_block_sum(float v, float *red)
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

__global__ void vk_block_reduce(const float *x, float *out, int n)
{
    __shared__ float red[32];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int base = bid * n;
    float sum = 0.0f;
    for (int j = tid; j < n; j += blockDim.x)
        sum += x[base + j];
    float total = vk_test_block_sum(sum, red);
    if (tid == 0)
        out[bid] = total;
}

__global__ void vk_noop_scalar(int tag)
{
    (void)tag;
}

#ifdef __cplusplus
}
#endif
