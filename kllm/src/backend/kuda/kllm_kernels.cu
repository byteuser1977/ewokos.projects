// kllm device kernels for the KUDA backend (Orin Nano / GA10B, sm_87).
//
// Compiled offline with nvcc -arch=sm_87 -cubin into kllm_ops.cubin and
// launched through libkuda.  The dequant-dot kernels are the Q4_K/Q6_K/Q8_0
// subset of spark/engine's cuda_backend.cu (same lane partition and reduction
// tree: one 32-lane group per row, 256-element super-blocks), specialised here
// to the weight types a dense llama-family model carries.  Every entry point is
// extern "C" so the host launches it by name through kuModuleGetFunction.

#include <math.h>
#include <stdint.h>

#include "kllm/q4k_layout.hpp"

using kllm::ScaleMin;
using kllm::half_to_float;
using kllm::kQ4KBlockBytes;
using kllm::kQ4KQuantsOffset;
using kllm::kQ4KScalesOffset;
using kllm::kQ6KBlockBytes;
using kllm::read_le16;
using kllm::scale_min_k4;

namespace {

constexpr int kQK_K = 256;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ6_K = 14;

constexpr int kMaxBatch = 16;
constexpr int kMatvecWarps = 4;

struct Head {
  float d;
  float m;
};

struct V8 {
  float u[8];
  float d;
  float m;
};

template <int T>
__device__ __forceinline__ constexpr int super_bytes() {
  return T == kTypeQ4_K ? 144 : T == kTypeQ6_K ? 210 : T == kTypeQ8_0 ? 272 : 0;
}

// Header for one 8-element group.  Q4_K/Q5_K share the 6-bit scale/min pack;
// Q6_K picks a signed 8-bit scale per 16 elements.
template <int T>
__device__ __forceinline__ Head head_of(const uint8_t* sb, int sub, int quarter) {
  Head h;
  h.m = 0.0f;
  if (T == kTypeQ4_K) {
    const float d = half_to_float(read_le16(sb));
    const float dmin = half_to_float(read_le16(sb + 2));
    const ScaleMin sm = scale_min_k4(sub, sb + kQ4KScalesOffset);
    h.d = __fmul_rn(d, float(sm.d));
    h.m = __fmul_rn(dmin, float(sm.m));
  } else if (T == kTypeQ6_K) {
    const float d = half_to_float(read_le16(sb + 208));
    const int hf = sub >> 2;
    const int t = sub & 3;
    const int raw = int(sb[192 + hf * 8 + (quarter >= 2 ? 1 : 0) + 2 * t]);
    const float s = __fmul_rn(d, float(raw > 127 ? raw - 256 : raw));
    h.d = s;
    h.m = __fmul_rn(32.0f, s);
  } else {
    h.d = half_to_float(read_le16(sb + sub * 34));
  }
  return h;
}

// Eight unscaled weights of quarter `quarter` of sub-block `sub`.
template <int T>
__device__ __forceinline__ void decode8(const uint8_t* sb, int sub, int quarter, float* u) {
  if (T == kTypeQ4_K) {
    const int g = sub >> 1;
    const bool hi = (sub & 1) != 0;
    const uint8_t* qs = sb + kQ4KQuantsOffset + g * 32 + quarter * 8;
    for (int i = 0; i < 8; ++i) {
      const uint32_t q = qs[i];
      u[i] = hi ? float(q >> 4) : float(q & 0xFu);
    }
  } else if (T == kTypeQ6_K) {
    const int hf = sub >> 2;
    const int t = sub & 3;
    const int l0 = quarter * 8;
    const uint8_t* ql = sb + hf * 64;
    const uint8_t* qh = sb + 128 + hf * 32;
    const int ql_off = (t & 1) ? 32 : 0;
    const int qh_shift = 2 * t;
    const bool nibble_hi = t >= 2;
    for (int i = 0; i < 8; ++i) {
      const int l = l0 + i;
      const uint32_t b = ql[l + ql_off];
      u[i] = float(int((nibble_hi ? (b >> 4) : (b & 0xFu)) |
                       (((qh[l] >> qh_shift) & 3u) << 4)));
    }
  } else {
    const int8_t* q = reinterpret_cast<const int8_t*>(sb + sub * 34 + 2 + quarter * 8);
    for (int i = 0; i < 8; ++i) u[i] = float(q[i]);
  }
}

template <int T>
__device__ __forceinline__ V8 decode_lane8(const uint8_t* sb, int lane) {
  const int sub = lane >> 2;
  const int quarter = lane & 3;
  V8 r;
  const Head h = head_of<T>(sb, sub, quarter);
  r.d = h.d;
  r.m = h.m;
  decode8<T>(sb, sub, quarter, r.u);
  return r;
}

__device__ __forceinline__ float simd_sum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
  return v;
}

__device__ __forceinline__ float dot4(float a0, float a1, float a2, float a3, float b0,
                                      float b1, float b2, float b3) {
  return __fmaf_rn(a3, b3, __fmaf_rn(a2, b2, __fmaf_rn(a1, b1, __fmul_rn(a0, b0))));
}

__device__ __forceinline__ float dot8x(const V8 v, const float* xp) {
  const float su = __fadd_rn(dot4(v.u[0], v.u[1], v.u[2], v.u[3], xp[0], xp[1], xp[2], xp[3]),
                             dot4(v.u[4], v.u[5], v.u[6], v.u[7], xp[4], xp[5], xp[6], xp[7]));
  const float sx = __fadd_rn(dot4(1.0f, 1.0f, 1.0f, 1.0f, xp[0], xp[1], xp[2], xp[3]),
                             dot4(1.0f, 1.0f, 1.0f, 1.0f, xp[4], xp[5], xp[6], xp[7]));
  return __fmaf_rn(v.d, su, -__fmul_rn(v.m, sx));
}

template <int T>
__device__ __forceinline__ float dot32(const uint8_t* sb, int sub, const float* xp) {
  Head h[4];
  h[0] = head_of<T>(sb, sub, 0);
  if (T == kTypeQ6_K) {
    h[1] = head_of<T>(sb, sub, 1);
    h[2] = head_of<T>(sb, sub, 2);
    h[3] = head_of<T>(sb, sub, 3);
  } else {
    const Head h23 = T == kTypeQ6_K ? head_of<T>(sb, sub, 2) : h[0];
    h[1] = h[0];
    h[2] = h23;
    h[3] = h23;
  }
  float u[8];
  float total = 0.0f;
  for (int k = 0; k < 4; ++k) {
    decode8<T>(sb, sub, k, u);
    const float* x = xp + k * 8;
    const float su = __fadd_rn(dot4(u[0], u[1], u[2], u[3], x[0], x[1], x[2], x[3]),
                               dot4(u[4], u[5], u[6], u[7], x[4], x[5], x[6], x[7]));
    const float sx = __fadd_rn(dot4(1.0f, 1.0f, 1.0f, 1.0f, x[0], x[1], x[2], x[3]),
                               dot4(1.0f, 1.0f, 1.0f, 1.0f, x[4], x[5], x[6], x[7]));
    total = __fadd_rn(total, __fmaf_rn(h[k].d, su, -__fmul_rn(h[k].m, sx)));
  }
  return total;
}

template <int T>
__device__ __forceinline__ void matvec_n_body(const uint8_t* __restrict__ w,
                                              const float* __restrict__ x,
                                              float* __restrict__ y, int rows, int cols) {
  constexpr int kSB = super_bytes<T>();
  const int nsb = cols / kQK_K;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kMatvecWarps + (threadIdx.x >> 5);
  if (row >= rows) return;
  const uint8_t* rowp = w + static_cast<size_t>(row) * nsb * kSB;
  float acc = 0.0f;
  for (int b = 0; b < nsb; ++b) {
    const float* xp = x + static_cast<size_t>(b) * kQK_K + lane * 8;
    const V8 v = decode_lane8<T>(rowp + static_cast<size_t>(b) * kSB, lane);
    acc = __fadd_rn(acc, dot8x(v, xp));
  }
  const float s = simd_sum(acc);
  if (lane == 0) y[row] = s;
}

template <int T>
__device__ __forceinline__ void matvec_w_body(const uint8_t* __restrict__ w,
                                              const float* __restrict__ x,
                                              float* __restrict__ y, int rows, int cols) {
  constexpr int kSB = super_bytes<T>();
  const int nsb = cols / kQK_K;
  const int lane = threadIdx.x & 31;
  const int sub = lane & 7;
  const int sbo = lane >> 3;
  const int row = blockIdx.x * kMatvecWarps + (threadIdx.x >> 5);
  if (row >= rows) return;
  const uint8_t* rowp = w + static_cast<size_t>(row) * nsb * kSB;
  float acc = 0.0f;
  for (int b = 0; b < nsb; b += 4) {
    const int sbi = b + sbo;
    if (sbi < nsb) {
      const float* xp = x + static_cast<size_t>(sbi) * kQK_K + sub * 32;
      acc = __fadd_rn(acc, dot32<T>(rowp + static_cast<size_t>(sbi) * kSB, sub, xp));
    }
  }
  const float s = simd_sum(acc);
  if (lane == 0) y[row] = s;
}

}  // namespace

extern "C" {

#ifndef KUDACC
__global__ void kllm_matvec_q4k_w(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                  float* __restrict__ y, int rows, int cols) {
  matvec_w_body<kTypeQ4_K>(w, x, y, rows, cols);
}
__global__ void kllm_matvec_q6k_w(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                  float* __restrict__ y, int rows, int cols) {
  matvec_w_body<kTypeQ6_K>(w, x, y, rows, cols);
}
__global__ void kllm_matvec_q8k_w(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                  float* __restrict__ y, int rows, int cols) {
  matvec_w_body<kTypeQ8_0>(w, x, y, rows, cols);
}
__global__ void kllm_matvec_q4k_n(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                  float* __restrict__ y, int rows, int cols) {
  matvec_n_body<kTypeQ4_K>(w, x, y, rows, cols);
}
__global__ void kllm_matvec_q6k_n(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                  float* __restrict__ y, int rows, int cols) {
  matvec_n_body<kTypeQ6_K>(w, x, y, rows, cols);
}
__global__ void kllm_matvec_q8k_n(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                  float* __restrict__ y, int rows, int cols) {
  matvec_n_body<kTypeQ8_0>(w, x, y, rows, cols);
}
#endif

// y[dst] += x[dst]
__global__ void kllm_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    dst[i] += src[i];
  }
}

// out[i] = silu(a[i]) * b[i]
__global__ void kllm_silu_mul(const float* __restrict__ a, const float* __restrict__ b,
                              float* __restrict__ out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    const float v = a[i];
    out[i] = v / (1.0f + expf(-v)) * b[i];
  }
}

// RMSNorm for `groups` rows of n values, gamma repeating every gamma_groups.
__global__ void kllm_rmsnorm(const float* __restrict__ x, const float* __restrict__ gamma,
                             float* __restrict__ y, int n, float eps, int gamma_groups) {
  const size_t base = static_cast<size_t>(blockIdx.x) * n;
  unsigned int g = blockIdx.x;
  if (gamma_groups > 1) {
    while (g >= static_cast<unsigned int>(gamma_groups))
      g -= static_cast<unsigned int>(gamma_groups);
  } else {
    g = 0;
  }
  const size_t gbase = static_cast<size_t>(g) * n;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = x[base + i];
    acc = __fmaf_rn(v, v, acc);
  }
  for (int off = 16; off; off >>= 1)
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  __shared__ float red[32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) red[wid] = acc;
  __syncthreads();
  const int nw = (blockDim.x + 31) >> 5;
  if (wid == 0) {
    float v = lane < nw ? red[lane] : 0.0f;
    for (int off = 16; off; off >>= 1)
      v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  const float inv = 1.0f / sqrtf(red[0] / static_cast<float>(n) + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    y[base + i] = x[base + i] * inv * gamma[gbase + i];
  }
}

// Rotary embedding, interleaved ggml pair order: row r rotates the adjacent
// pair (x[2j], x[2j+1]) by pos * base^(-2j/cols) / ff[j].  `ff` may be null.
__global__ void kllm_rope(float* __restrict__ x, int rows, int cols, int pos, float base,
                          const float* __restrict__ ff) {
  const int half = cols / 2;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * half) return;
  const int row = idx / half;
  const int j = idx % half;
  float freq = powf(base, -(float)(2 * j) / (float)cols);
  if (ff) freq /= ff[j];
  const float ang = (float)pos * freq;
  const float c = cosf(ang);
  const float s = sinf(ang);
  float* p = x + static_cast<size_t>(row) * cols + 2 * j;
  const float x0 = p[0];
  const float x1 = p[1];
  p[0] = x0 * c - x1 * s;
  p[1] = x0 * s + x1 * c;
}

// NeoX split-half rotary embedding over the first n_rot values of each
// cols-wide row.  ff may be null (no rope_freqs scaling).
__global__ void kllm_rope_neox(float* __restrict__ x, int rows, int cols, int n_rot, int pos,
                               float base, const float* __restrict__ ff) {
  const int half = n_rot / 2;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * half) return;
  const int row = idx / half;
  const int j = idx % half;
  float freq = powf(base, -(float)(2 * j) / (float)n_rot);
  if (ff) freq /= ff[j];
  const float ang = (float)pos * freq;
  const float c = cosf(ang);
  const float s = sinf(ang);
  float* p = x + static_cast<size_t>(row) * cols;
  const float x0 = p[j];
  const float x1 = p[j + half];
  p[j] = x0 * c - x1 * s;
  p[j + half] = x0 * s + x1 * c;
}

__global__ void kllm_scale_inplace(float* __restrict__ x, float s, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    x[i] *= s;
  }
}

// One query through grouped-query attention over an F32 KV cache laid out
// [n_kv][n_head_kv][head_dim].  One block per query head.  The logits live in
// static shared memory (up to 2048 cached cells) next to 32 reduction slots.
__global__ void kllm_gqa_decode(const float* __restrict__ q, const float* __restrict__ kc,
                                const float* __restrict__ vc, float* __restrict__ out,
                                int n_kv, int n_head, int n_head_kv, int hd, float scale) {
  __shared__ float smem[2048 + 32];
  if (n_kv > 2048) return;
  float* scores = smem;
  float* red = smem + n_kv;
  const int h = blockIdx.x;
  const int group = n_head / n_head_kv;
  const int kvh = h / group;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  const float* qh = q + static_cast<size_t>(h) * hd;

  for (int i = warp; i < n_kv; i += nwarps) {
    const float* kr = kc + (static_cast<size_t>(i) * n_head_kv + kvh) * hd;
    float acc = 0.0f;
    for (int d = lane; d < hd; d += 32) acc = __fmaf_rn(qh[d], kr[d], acc);
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) scores[i] = acc * scale;
  }
  __syncthreads();

  float m = -INFINITY;
  for (int i = tid; i < n_kv; i += blockDim.x) m = fmaxf(m, scores[i]);
  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
  if (lane == 0) red[warp] = m;
  __syncthreads();
  if (tid < 32) {
    float v = tid < nwarps ? red[tid] : -INFINITY;
    for (int off = 16; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (tid == 0) red[0] = v;
  }
  __syncthreads();
  m = red[0];

  float s = 0.0f;
  for (int i = tid; i < n_kv; i += blockDim.x) {
    const float e = expf(scores[i] - m);
    scores[i] = e;
    s += e;
  }
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
  if (lane == 0) red[warp] = s;
  __syncthreads();
  if (tid < 32) {
    float v = tid < nwarps ? red[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (tid == 0) red[0] = v;
  }
  __syncthreads();
  const float inv = 1.0f / red[0];

  for (int d = tid; d < hd; d += blockDim.x) {
    float acc = 0.0f;
    for (int i = 0; i < n_kv; ++i) {
      acc = __fmaf_rn(scores[i], vc[(static_cast<size_t>(i) * n_head_kv + kvh) * hd + d], acc);
    }
    out[static_cast<size_t>(h) * hd + d] = acc * inv;
  }
}

// Greedy argmax over n logits, leaving the index at *out.
__global__ void kllm_argmax(const float* __restrict__ x, int n, int* __restrict__ out) {
  __shared__ float best_v[256];
  __shared__ int best_i[256];
  const int tid = threadIdx.x;
  float bv = -INFINITY;
  int bi = 0;
  for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x) {
    if (x[i] > bv) {
      bv = x[i];
      bi = i;
    }
  }
  best_v[tid] = bv;
  best_i[tid] = bi;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) {
      if (best_v[tid + stride] > best_v[tid]) {
        best_v[tid] = best_v[tid + stride];
        best_i[tid] = best_i[tid + stride];
      }
    }
    __syncthreads();
  }
  if (tid == 0) out[0] = best_i[0];
}


// ---------------------------------------------------------------------------
// Coalesced warp-per-row quantized GEMV (standard ggml row-major blocks).
// Lane l owns bytes [4l,4l+4) of each Q4_K super-block / one 16-lane slice
// of each Q6_K super-block, so every warp load is contiguous across lanes.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum_down(float v) {
  for (int k = 16; k > 0; k >>= 1) v += __shfl_down_sync(0xffffffffu, v, k);
  return v;
}

__global__ void kllm_q5k_row_fast(const uint8_t* __restrict__ W, float* __restrict__ y,
                                  int row, int K) {
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= K) return;
  const int nb = K / 256;
  const int b = o >> 8, r = o & 255;
  const int j = r >> 5, l = r & 31;
  const uint8_t* blk = W + (static_cast<size_t>(row) * nb + b) * 176;
  const float d = half_to_float(read_le16(blk));
  const float dmin = half_to_float(read_le16(blk + 2));
  const ScaleMin sm = scale_min_k4(j, blk + 4);
  const float ds = d * static_cast<float>(sm.d);
  const float mm = dmin * static_cast<float>(sm.m);
  const uint8_t byte = blk[48 + (j >> 1) * 32 + l];
  uint32_t v = (j & 1) ? (byte >> 4) : (byte & 0xF);
  v |= (static_cast<uint32_t>(blk[16 + l] >> j) & 1u) << 4;
  y[o] = ds * static_cast<float>(v) - mm;
}

__global__ void kllm_gemv_q4k(const uint8_t* __restrict__ W, const float* __restrict__ x,
                              float* __restrict__ y, int N, int K) {
  const int nb = K / 256;
  const int lane = threadIdx.x & 31;
  const int nw = (gridDim.x * blockDim.x) >> 5;
  const int p = lane >> 3;
  const int off = (lane & 7) * 4;
  for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N; row += nw) {
    const uint8_t* rowp = W + static_cast<size_t>(row) * nb * 144;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
      const uint8_t* blk = rowp + static_cast<size_t>(b) * 144;
      const float d = half_to_float(read_le16(blk));
      const float dmin = half_to_float(read_le16(blk + 2));
      const uint32_t q = *reinterpret_cast<const uint32_t*>(blk + 16 + lane * 4);
      const ScaleMin s0 = scale_min_k4(2 * p, blk + 4);
      const ScaleMin s1 = scale_min_k4(2 * p + 1, blk + 4);
      const float ds0 = d * static_cast<float>(s0.d);
      const float mm0 = dmin * static_cast<float>(s0.m);
      const float ds1 = d * static_cast<float>(s1.d);
      const float mm1 = dmin * static_cast<float>(s1.m);
      const float* xb = x + static_cast<size_t>(b) * 256 + 64 * p + off;
      const float4 a = *reinterpret_cast<const float4*>(xb);
      const float4 c = *reinterpret_cast<const float4*>(xb + 32);
      acc += (ds0 * static_cast<float>(q & 0xFu) - mm0) * a.x;
      acc += (ds1 * static_cast<float>((q >> 4) & 0xFu) - mm1) * c.x;
      acc += (ds0 * static_cast<float>((q >> 8) & 0xFu) - mm0) * a.y;
      acc += (ds1 * static_cast<float>((q >> 12) & 0xFu) - mm1) * c.y;
      acc += (ds0 * static_cast<float>((q >> 16) & 0xFu) - mm0) * a.z;
      acc += (ds1 * static_cast<float>((q >> 20) & 0xFu) - mm1) * c.z;
      acc += (ds0 * static_cast<float>((q >> 24) & 0xFu) - mm0) * a.w;
      acc += (ds1 * static_cast<float>(q >> 28) - mm1) * c.w;
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc;
  }
}

__global__ void kllm_gemv_q6k(const uint8_t* __restrict__ W, const float* __restrict__ x,
                              float* __restrict__ y, int N, int K) {
  const int nb = K / 256;
  const int lane = threadIdx.x & 31;
  const int nw = (gridDim.x * blockDim.x) >> 5;
  const int is = lane >> 4;
  const int l = lane & 15;
  for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < N; row += nw) {
    const uint8_t* rowp = W + static_cast<size_t>(row) * nb * 210;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
      const uint8_t* blk = rowp + static_cast<size_t>(b) * 210;
      const float d = half_to_float(read_le16(blk + 208));
      for (int chunk = 0; chunk < 256; chunk += 128) {
        const uint8_t* ql = blk + chunk / 2;
        const uint8_t* qh = blk + 128 + chunk / 4;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192) + chunk / 16;
        const float s0 = d * static_cast<float>(sc[is]);
        const float s1 = d * static_cast<float>(sc[is + 2]);
        const float s2 = d * static_cast<float>(sc[is + 4]);
        const float s3 = d * static_cast<float>(sc[is + 6]);
        const uint8_t b0 = ql[is * 16 + l];
        const uint8_t b1 = ql[is * 16 + 32 + l];
        const uint8_t bh = qh[is * 16 + l];
        const int q0 = (static_cast<int>(b0 & 0xFu) | ((static_cast<int>(bh) & 3) << 4)) - 32;
        const int q1 = (static_cast<int>(b1 & 0xFu) | ((static_cast<int>(bh >> 2) & 3) << 4)) - 32;
        const int q2 = (static_cast<int>(b0 >> 4) | ((static_cast<int>(bh >> 4) & 3) << 4)) - 32;
        const int q3 = (static_cast<int>(b1 >> 4) | ((static_cast<int>(bh >> 6) & 3) << 4)) - 32;
        const float* x0 = x + static_cast<size_t>(b) * 256 + chunk + is * 16;
        acc += (s0 * static_cast<float>(q0)) * x0[l];
        acc += (s1 * static_cast<float>(q1)) * x0[l + 32];
        acc += (s2 * static_cast<float>(q2)) * x0[l + 64];
        acc += (s3 * static_cast<float>(q3)) * x0[l + 96];
      }
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc;
  }
}

// ---------------------------------------------------------------------------
// Legacy qwen4exp engine helpers (HC mixers, DeltaNet recurrence, MoE tail).
// ---------------------------------------------------------------------------
__global__ void kllm_gemv_bf16(const uint16_t* __restrict__ W, const float* __restrict__ x,
                               float* __restrict__ y, int N, int K) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = tid & 31;
  const int nw = (gridDim.x * blockDim.x) >> 5;
  if ((K & 7) == 0 && (((uintptr_t)W | (uintptr_t)x) & 15u) == 0) {
    const int jn = (tid >> 5);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int row = jn; row < N; row += nw) {
      const uint4* w4 = reinterpret_cast<const uint4*>(
          W + static_cast<size_t>(row) * K);
      float acc = 0.0f;
      const int n8 = K >> 3;
      for (int j = lane; j < n8; j += 32) {
        const uint4 u = w4[j];
        const float4 xa = x4[j * 2];
        const float4 xb = x4[j * 2 + 1];
        const float f0 = __uint_as_float(u.x << 16);
        const float f1 = __uint_as_float(u.x & 0xFFFF0000u);
        const float f2 = __uint_as_float(u.y << 16);
        const float f3 = __uint_as_float(u.y & 0xFFFF0000u);
        const float f4 = __uint_as_float(u.z << 16);
        const float f5 = __uint_as_float(u.z & 0xFFFF0000u);
        const float f6 = __uint_as_float(u.w << 16);
        const float f7 = __uint_as_float(u.w & 0xFFFF0000u);
        acc = __fmaf_rn(f0, xa.x, acc);
        acc = __fmaf_rn(f1, xa.y, acc);
        acc = __fmaf_rn(f2, xa.z, acc);
        acc = __fmaf_rn(f3, xa.w, acc);
        acc = __fmaf_rn(f4, xb.x, acc);
        acc = __fmaf_rn(f5, xb.y, acc);
        acc = __fmaf_rn(f6, xb.z, acc);
        acc = __fmaf_rn(f7, xb.w, acc);
      }
      acc = warp_sum_down(acc);
      if (lane == 0) y[row] = acc;
    }
    return;
  }
  for (int row = (tid >> 5); row < N; row += nw) {
    const uint16_t* wp = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
      union { uint32_t u; float f; } cvt;
      cvt.u = static_cast<uint32_t>(wp[k]) << 16;
      acc = __fmaf_rn(cvt.f, x[k], acc);
    }
    acc = warp_sum_down(acc);
    if (lane == 0) y[row] = acc;
  }
}

__global__ void kllm_gated_add(float* __restrict__ out, const float* __restrict__ x,
                               const float* __restrict__ gate, int n, int n_tokens) {
  const size_t total = static_cast<size_t>(n) * n_tokens;
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const int t = static_cast<int>(idx / n);
    const float g = 1.0f / (1.0f + expf(-gate[t]));
    out[idx] += g * x[idx];
  }
}

struct KllmWeighted { float w[16]; int slot[16]; };

#ifndef KUDACC
__global__ void kllm_weighted_sum(const float* __restrict__ d, float* __restrict__ out, int n,
                                  int n_slots, KllmWeighted ww) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    float acc = 0.0f;
    for (int s = 0; s < n_slots; ++s) {
      const int slot = ww.slot[s];
      acc += ww.w[s] * d[static_cast<size_t>(slot) * n + i];
    }
    out[i] = acc;
  }
}
#endif

__global__ void kllm_hc_lo_post(float* __restrict__ lo, float* __restrict__ out, int n_lo,
                                int n_tail, float scale, int n_tokens) {
  const int n_rows = n_lo + n_tail;
  const size_t total = static_cast<size_t>(n_tokens) * n_rows;
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const int t = static_cast<int>(idx / n_rows);
    const int j = static_cast<int>(idx % n_rows);
    if (j < n_lo) {
      const float v = lo[idx] * scale;
      out[static_cast<size_t>(t) * n_lo + j] = v / (1.0f + expf(-v));
    } else {
      lo[idx] *= scale;
    }
  }
}

__global__ void kllm_hc_mix(const float* __restrict__ xn, const float* __restrict__ gate,
                            float* __restrict__ out, int hc, int n_embd, float scale,
                            int n_tokens) {
  const size_t total = static_cast<size_t>(n_tokens) * n_embd;
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const size_t t = idx / n_embd;
    const size_t i = idx % n_embd;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
      const size_t o = (t * hc + c) * n_embd + i;
      const float g = 1.0f / (1.0f + expf(-gate[o]));
      acc += xn[o] * g;
    }
    out[idx] = acc * scale;
  }
}

__global__ void kllm_hc_combine(float* __restrict__ res, const float* __restrict__ block,
                                const float* __restrict__ inject, int hc, int n_embd,
                                int n_tokens, int inj_stride) {
  const size_t total = static_cast<size_t>(n_tokens) * hc * n_embd;
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
    const size_t t = idx / (static_cast<size_t>(hc) * n_embd);
    const size_t rem = idx % (static_cast<size_t>(hc) * n_embd);
    const int c = static_cast<int>(rem / n_embd);
    const size_t i = rem % n_embd;
    const float wgt = 2.0f / (1.0f + expf(-inject[t * inj_stride + c]));
    res[idx] += block[t * n_embd + i] * wgt;
  }
}

// One-head-per-block gated delta rule + gated RMSNorm (matches the CPU twin in
// cpu_backend.cpp: state row j holds the S outputs for the head).  q/k are
// staged once per block in shared memory; the old body re-read and
// re-normalised them in every one of the S threads.  Each state row is walked
// twice instead of three times (the decay is folded into the k dot pass).
// PLE gated-value projection.  One 512-thread block per residual stream
// reproduces ggml_reduce_row's accumulation topology, then applies the
// sigmoid-sqrt gate and scales the value vector in place.
__global__ void kllm_ple_gated_value(const float* __restrict__ key,
                                     const float* __restrict__ query,
                                     const float* __restrict__ value,
                                     float* __restrict__ gated, int groups, int n) {
  __shared__ float posted[16];
  __shared__ float s_gate;
  const int g = blockIdx.x;
  const int tid = threadIdx.x;  // 0..511
  const float* k = key + static_cast<size_t>(g) * n;
  const float* q = query + static_cast<size_t>(g) * n;
  float sum_temp[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int i = tid; i < n;) {
    float temp[8];
    for (int j = 0; j < 8; ++j) {
      temp[j] = i < n ? __fmul_rn(k[i], q[i]) : 0.0f;
      i += 512;
    }
    for (int j = 0; j < 8; ++j) sum_temp[j] = __fadd_rn(sum_temp[j], temp[j]);
  }
  float s = 0.0f;
  for (int j = 0; j < 8; ++j) s = __fadd_rn(s, sum_temp[j]);
  for (int off = 16; off > 0; off >>= 1)
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, off));
  if ((tid & 31) == 0) posted[tid >> 5] = s;
  __syncthreads();
  if (tid < 32) {
    float v = tid < 16 ? posted[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (tid == 0) {
      const float inv_sqrt = 1.0f / sqrtf(static_cast<float>(n));
      const float sc = __fmul_rn(v, inv_sqrt);
      float abs_sc = fabsf(sc);
      if (abs_sc < 1e-6f) abs_sc = 1e-6f;
      const float mag = sqrtf(abs_sc);
      const float sg = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
      const float arg = __fmul_rn(sg, mag);
      const float e = __expf(-arg);
      s_gate = __fdividef(1.0f, __fadd_rn(1.0f, e));
    }
  }
  __syncthreads();
  const float gate = s_gate;
  const float* val = value;
  float* out = gated + static_cast<size_t>(g) * n;
  for (int i = tid; i < n; i += 512) out[i] = __fmul_rn(val[i], gate);
}

// PLE depthwise causal convolution (kernel=4, dilation=ngram_size) and the
// residual add.  One thread per channel owns its [3*dilation] history row.
__global__ void kllm_ple_conv_add(float* __restrict__ hidden,
                                  const float* __restrict__ gated,
                                  const float* __restrict__ normalized,
                                  const float* __restrict__ weights,
                                  float* __restrict__ history, int channels,
                                  int dilation, int n_tokens) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  const int hist = 3 * dilation;
  float* win = history + static_cast<size_t>(c) * hist;
  const float* w = weights + static_cast<size_t>(c) * 4;
  for (int t = 0; t < n_tokens; ++t) {
    const size_t off = static_cast<size_t>(t) * channels + c;
    const float x = normalized[off];
    const float y0 = win[0];
    const float y1 = win[dilation];
    const float y2 = win[2 * dilation];
    const float lo = __fmaf_rn(w[1], y1, __fmaf_rn(w[0], y0, 0.0f));
    const float hi = __fmaf_rn(w[3], x, __fmaf_rn(w[2], y2, 0.0f));
    const float sum =
        __fadd_rn(__fadd_rn(__fadd_rn(lo, 0.0f), __fadd_rn(hi, 0.0f)), 0.0f);
    const float silu = __fdividef(sum, __fadd_rn(1.0f, __expf(-sum)));
    for (int j = 0; j + 1 < hist; ++j) win[j] = win[j + 1];
    win[hist - 1] = x;
    hidden[off] = __fadd_rn(hidden[off], __fadd_rn(gated[off], silu));
  }
}


__global__ void kllm_deltanet_step(const float* __restrict__ conv_out,
                                   const float* __restrict__ z,
                                   const float* __restrict__ ba,
                                   const float* __restrict__ dt_bias,
                                   const float* __restrict__ a,
                                   const float* __restrict__ norm,
                                   float* __restrict__ ssm, float* __restrict__ out,
                                   int nk, int nv, int S, float eps) {
  __shared__ float osh[512];
  __shared__ float qr[512];
  __shared__ float kr[512];
  __shared__ __align__(16) float shq[512];
  __shared__ __align__(16) float shk[512];
  __shared__ float s_decay, s_beta;
  const int h = blockIdx.x;
  const int j = threadIdx.x;
  if (h >= nv || j >= S) return;
  const int hk = h % nk;
  const float* q = conv_out + static_cast<size_t>(hk) * S;
  const float* k = conv_out + static_cast<size_t>(nk + hk) * S;
  const float* v = conv_out + static_cast<size_t>(2 * nk + h) * S;
  if ((S & 3) == 0) {
    const float4* q4 = reinterpret_cast<const float4*>(q);
    const float4* k4 = reinterpret_cast<const float4*>(k);
    float4* sq4 = reinterpret_cast<float4*>(shq);
    float4* sk4 = reinterpret_cast<float4*>(shk);
    if (j < (S >> 2)) {
      sq4[j] = q4[j];
      sk4[j] = k4[j];
    }
  } else {
    shq[j] = q[j];
    shk[j] = k[j];
  }
  if (j == 0) {
    const float alpha = ba[nv + h] + dt_bias[h];
    const float sp = alpha > 20.0f ? alpha : logf(1.0f + expf(alpha));
    s_decay = expf(sp * a[h]);
    s_beta = 1.0f / (1.0f + expf(-ba[h]));
  }
  __syncthreads();
  qr[j] = shq[j] * shq[j];
  kr[j] = shk[j] * shk[j];
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (j < stride) {
      qr[j] += qr[j + stride];
      kr[j] += kr[j + stride];
    }
    __syncthreads();
  }
  const float q_inv = 1.0f / sqrtf(qr[0] + eps);
  const float k_inv = 1.0f / sqrtf(kr[0] + eps);
  const float decay = s_decay;
  const float beta = s_beta;
  // State layout [h][i * S + j]: for a fixed i, threads j read/write one
  // contiguous row across the block instead of striding by S.
  float* base = ssm + static_cast<size_t>(h) * S * S + j;
  // First pass only reads: the decayed value is recomputed from the original
  // state on the update pass, saving one full state write/read pair.
  float sk = 0.0f;
  for (int i = 0; i < S; ++i) {
    const float r = base[static_cast<size_t>(i) * S] * decay;
    sk += r * shk[i];
  }
  const float delta = (v[j] - sk * k_inv) * beta;
  const float kd = k_inv * delta;
  float o = 0.0f;
  for (int i = 0; i < S; ++i) {
    const size_t idx = static_cast<size_t>(i) * S;
    float r = base[idx] * decay;
    r += shk[i] * kd;
    base[idx] = r;
    o += r * shq[i];
  }
  o *= q_inv / sqrtf(static_cast<float>(S));
  osh[j] = o * o;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (j < stride) osh[j] += osh[j + stride];
    __syncthreads();
  }
  const float inv = 1.0f / sqrtf(osh[0] / static_cast<float>(S) + eps);
  const float gate = 1.0f / (1.0f + expf(-z[static_cast<size_t>(h) * S + j]));
  out[static_cast<size_t>(h) * S + j] = o * inv * norm[j] * gate;
}

}  // extern "C"
