// Gemma4 fused decode kernels. Included by kllm_ops_all.cu after the KUDA
// GEMV operators so the packed IMMA helpers (T4_PAIR/T4_PACK_WARP_STRIDE and
// the radix-16 digit table) are in scope.

#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float kllm_ffn_norm_sum(float ss, float* red, int warps) {
  for (int o = 16; o; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0 && wid < warps) red[wid] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (int w = 0; w < warps; w++) tot += red[w];
  return tot;
}

// Bit-exact copy of rms_add.cu's 512-thread cols==2560 fast path:
//   y = r + gamma * x * inv;  inv = rsqrt(mean(x^2) + eps)
// writes y to XN (shared) and, on block 0, also to y_global.
__device__ __forceinline__ void gemma_rms_add_2560(const float* x, const float* gamma,
                                                  const float* r, float* XN,
                                                  float* y_global, float* red,
                                                  float eps) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  float v[5];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 5; i++) v[i] = x[tid + i * 512];
#pragma unroll
  for (int i = 0; i < 5; i++) ss += v[i] * v[i];
  __syncthreads();
  for (int o = 16; o; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
  if (lane == 0 && wid < 16) red[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float t = lane < 16 ? red[lane] : 0.0f;
    for (int o = 16; o; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
    if (lane == 0) red[0] = t;
  }
  __syncthreads();
  const float inv = rsqrtf(red[0] / 2560.0f + eps);
  float g[5], a[5];
#pragma unroll
  for (int i = 0; i < 5; i++) {
    int j = tid + i * 512;
    g[i] = gamma[j];
    a[i] = r[j];
  }
#pragma unroll
  for (int i = 0; i < 5; i++) {
    int j = tid + i * 512;
    float w = a[i] + g[i] * v[i] * inv;
    XN[j] = w;
    if (blockIdx.x == 0 && y_global != nullptr) y_global[j] = w;
  }
  __syncthreads();
}

}  // namespace

extern "C" {

// Gemma4 FFN with the post-attention residual RMSNorm fused in front:
//   p = x + post_gamma * rmsnorm(oproj)      (stored to out_res, and read by
//                                             every block from shared)
//   xn = ffn_gamma * rmsnorm(p)              (in shared)
//   h = gelu(gate(xn)) * up(xn)
// cols must be 2560 (Gemma-4-E4B).  Grid 16 x 320 threads matches the
// standalone q4k_ffn_an_2560 launch geometry.
__global__ void gemma_ffn_an_2560(const uint8_t* Wg, const uint8_t* Wu, float* h,
                                  int N, const float* oproj, const float* xres,
                                  const float* post_gamma, float* out_res,
                                  const float* ffn_gamma, int K, float eps) {
  constexpr int KMAX = 2560;
  constexpr int NSEG = KMAX / 256;
  __shared__ __align__(16) float XN[KMAX];
  __shared__ float red[16];
  __shared__ uint2 BT[NSEG * 4 * 32];
  __shared__ float X[NSEG * 8];
  __shared__ float XS[NSEG];
  if (K != KMAX) return;
  const int gelu = eps < 0.0f;
  const float eps_abs = gelu ? -eps : eps;

  // stage 1: rms_add against post_gamma (blockDim 320).  Replicate the
  // 512-lane value grouping by evaluating each logical lane from 512 lanes;
  // threads 0..319 also handle logical lanes 320..511 (192 extra).
  {
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    __shared__ float lsum[512];
    __shared__ float wsum[16];
    for (int pass = 0; pass < 2; pass++) {
      int l = tid + pass * 320;
      if (l < 512) {
        float v[5];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 5; i++) v[i] = oproj[l + i * 512];
#pragma unroll
        for (int i = 0; i < 5; i++) ss += v[i] * v[i];
        lsum[l] = ss;
      }
    }
    __syncthreads();
    if (wid == 0) {
      // Reduce each logical 32-lane warp with the exact shfl_down tree order.
      for (int lw = 0; lw < 16; lw++) {
        float t = lsum[lw * 32 + lane];
        for (int o = 16; o; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
        if (lane == 0) wsum[lw] = t;
      }
      float t = lane < 16 ? wsum[lane] : 0.0f;
      for (int o = 16; o; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
      if (lane == 0) red[0] = t;
    }
    __syncthreads();
    const float inv1 = rsqrtf(red[0] / 2560.0f + eps_abs);
    for (int pass = 0; pass < 2; pass++) {
      int l = tid + pass * 320;
      if (l < 512) {
        float v[5], g[5], a[5];
#pragma unroll
        for (int i = 0; i < 5; i++) v[i] = oproj[l + i * 512];
#pragma unroll
        for (int i = 0; i < 5; i++) {
          int j = l + i * 512;
          g[i] = post_gamma[j];
          a[i] = xres[j];
        }
#pragma unroll
        for (int i = 0; i < 5; i++) {
          int j = l + i * 512;
          float w = a[i] + g[i] * v[i] * inv1;
          XN[j] = w;
          if (blockIdx.x == 0) out_res[j] = w;
        }
      }
    }
    __syncthreads();
  }

  // stage 2: exact an_build norm over XN (256 active threads, float4 lanes).
  {
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float4* g4 = (const float4*)ffn_gamma;
    float4* x4 = (float4*)XN;
    float ss = 0.0f;
    if (tid < 256) {
      for (int j = tid; j < (K >> 2); j += 256) {
        float4 w = x4[j];
        ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
      }
    }
    for (int o = 16; o; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0 && wid < 8) red[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; w++) tot += red[w];
    const float inv = rsqrtf(tot / (float)K + eps_abs);
    if (tid < 256) {
      for (int j = tid; j < (K >> 2); j += 256) {
        float4 w = x4[j], g = g4[j];
        x4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                            w.z * inv * g.z, w.w * inv * g.w);
      }
    }
    __syncthreads();
  }

  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  int nw = (gridDim.x * blockDim.x) >> 5;
  int nb = K / 256;
  int groups = (N + 15) / 16;
  if ((int)(blockIdx.x * (blockDim.x >> 5)) >= groups) return;
  float pw = t == 0 ? 1.0f : t == 1 ? 256.0f : t == 2 ? 65536.0f : 16777216.0f;
  int zero = 0;
  const int packed = 1;
  for (int b = threadIdx.x >> 5; b < nb; b += blockDim.x >> 5) {
    T4_PACK_WARP_STRIDE(XN + b * 256, b, 32);
  }
  __syncthreads();
  for (int lg = warp; lg < groups; lg += nw) {
    float r0[2], r1[2];
    for (int m = 0; m < 2; m++) {
      const uint8_t* W = m ? Wu : Wg;
      float ra0 = 0.0f, ra1 = 0.0f;
      for (int b = 0; b < nb; b++) {
        const uint8_t* G = W + ((size_t)lg * nb + b) * 2304;
        const uint8_t* B0 = G + 256 + lane * 8;
        const uint8_t* B1 = B0 + 256;
        uint4 h0 = *((const uint4*)G + g);
        uint4 h1 = *((const uint4*)G + g + 8);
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
      r0[m] = ra0;
      r1[m] = ra1;
    }
    if (t == 0) {
      int i0 = lg * 16 + g, i1 = i0 + 8;
      if (i0 < N) {
        float v = r0[0];
        if (gelu) {
          float tt = (0.044715f * v) * v;
          float inner = 0.7978845608f * fmaf(v, tt, v);
          h[i0] = 0.5f * v * (1.0f + tanhf(inner)) * r0[1];
        } else {
          float d = 1.0f + expf(-v);
          h[i0] = (d == INFINITY ? v * 0.0f : v / d) * r0[1];
        }
      }
      if (i1 < N) {
        float v = r1[0];
        if (gelu) {
          float tt = (0.044715f * v) * v;
          float inner = 0.7978845608f * fmaf(v, tt, v);
          h[i1] = 0.5f * v * (1.0f + tanhf(inner)) * r1[1];
        } else {
          float d = 1.0f + expf(-v);
          h[i1] = (d == INFINITY ? v * 0.0f : v / d) * r1[1];
        }
      }
    }
  }
}

// Gemma4 PLE gate with the post-FFN residual RMSNorm fused in front:
//   x = proj_new + ffn_post_gamma * rmsnorm(down)   (stored to x_out)
//   gate[i] = gelu(ple_gate[i] . x) * ple_u[i]
// cols must be 2560, rows=256; grid 16 x 512 threads (256 warps, 1 row/warp).
__global__ void gemma_ple_gate_2560(const float* W, const float* down,
                                    const float* ffn_post, const float* proj_new,
                                    float* x_out, const float* ple_u, float* y,
                                    int N, int K, float eps) {
  __shared__ __align__(16) float XN[2560];
  __shared__ float red[16];
  if (K != 2560 || N != 256) return;
  gemma_rms_add_2560(down, ffn_post, proj_new, XN, x_out, red, eps);

  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int warp = tid >> 5, lane = tid & 31;
  int nw = (gridDim.x * blockDim.x) >> 5;
  const float4* x4 = (const float4*)XN;
  for (int i = warp; i < N; i += nw) {
    const float4* w4 = (const float4*)(W + (size_t)i * K);
    float acc = 0.0f;
    for (int j = lane; j < (K >> 2); j += 32) {
      float4 a = w4[j], b = x4[j];
      acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int o = 16; o; o >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) {
      float v = acc;
      float t = (0.044715f * v) * v;
      float inner = 0.7978845608f * fmaf(v, t, v);
      y[i] = 0.5f * v * (1.0f + tanhf(inner)) * ple_u[i];
    }
  }
}

}  // extern "C"
