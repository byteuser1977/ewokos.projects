// Sub-warp cooperative IQ GEMV for the KUDA backend.
//
// The scalar IQ kernels decode one row per thread, which leaves the GPU with
// only N active threads and stalls on the dependent codebook/grid loads.
// Here G lanes cooperate on one row (G = next power of two >= superblock
// count, capped at 32): each lane decodes a subset of 256-weight super-blocks
// with the exact same *_row_dot helper the per-type kernels use, then the
// lanes reduce in a fixed butterfly. Both matvec_device() and matvec_group()
// dispatch this same kernel, so the grouped and per-member paths stay bitwise
// identical.

struct KllmGroupOffs {
  uint32_t w_off[32];
  uint32_t x_off[32];
};

namespace {

__device__ __forceinline__ int kllm_iq_block_bytes(int qtype) {
  switch (qtype) {
    case 19: return 50;   // IQ1_S
    case 29: return 56;   // IQ1_M
    case 16: return 66;   // IQ2_XXS
    case 17: return 74;   // IQ2_XS
    case 22: return 82;   // IQ2_S
    case 18: return 98;   // IQ3_XXS
    case 21: return 110;  // IQ3_S
    case 23: return 136;  // IQ4_XS
    default: return 0;
  }
}

__device__ __forceinline__ float kllm_iq_block_dot(int qtype, const uint8_t* blk,
                                                   const float* x, const uint8_t* aux,
                                                   const uint8_t* ksigns) {
  switch (qtype) {
    case 19: return iq1s_row_dot(blk, x, 1, aux);
    case 29: return iq1m_row_dot(blk, x, 1, aux);
    case 16: return iq2xxs_row_dot(blk, x, 1, aux, ksigns);
    case 17: return iq2xs_row_dot(blk, x, 1, aux, ksigns);
    case 22: return iq2s_row_dot(blk, x, 1, aux);
    case 18: return iq3xxs_row_dot(blk, x, 1, aux, ksigns);
    case 21: return iq3s_row_dot(blk, x, 1, aux);
    case 23: return iq4xs_row_dot(blk, x, 1, aux);
    default: return 0.0f;
  }
}

}  // namespace

extern "C" {

// Warp-per-row IQ4_XS GEMV for resident matrices (qkvz/attention/ssm_out).
// 32 lanes cover one 256-weight super-block: lane = sub-block*4 + quarter,
// each lane owns eight consecutive weights of that sub-block.  This is four
// times the per-row parallelism of the sub-warp path, which matters for the
// large resident projections that run every token.
#ifndef KUDACC
__global__ void kllm_iq4xs_gemv_warp(const uint8_t* __restrict__ W,
                                     const float* __restrict__ x,
                                     float* __restrict__ y, int N, int K, int count,
                                     const uint8_t* __restrict__ kv,
                                     KllmGroupOffs offs) {
  const int nb = K / 256;
  if (nb <= 0 || N <= 0 || count <= 0) return;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nw = (gridDim.x * blockDim.x) >> 5;
  const int total = N * count;
  const int sub = lane >> 2;
  const int qtr = lane & 3;
  const int hi = qtr >> 1;
  const int jstart = (qtr & 1) * 8;
  const int8_t* val = reinterpret_cast<const int8_t*>(kv);
  // Keep the 16-entry codebook in lanes 0..15 so each weight lookup is one
  // shuffle instead of a global byte load.
  const float tval = static_cast<float>(val[lane & 15]);
  for (int idx = warp; idx < total; idx += nw) {
    const int m = idx / N;
    const int r = idx - m * N;
    const uint8_t* row =
        W + offs.w_off[m] + static_cast<size_t>(r) * nb * 136u;
    const float* xm =
        reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(x) +
                                      offs.x_off[m]);
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
      const uint8_t* blk = row + static_cast<size_t>(b) * 136u;
      const float d = qk_h2f(qk_rd16(blk));
      const uint16_t sh = qk_rd16(blk + 2);
      const uint8_t* sl = blk + 4;
      const uint8_t* qs = blk + 8 + sub * 16 + jstart;
      const int ls = ((sl[sub >> 1] >> (4 * (sub & 1))) & 0xf) |
                     (((sh >> (2 * sub)) & 3) << 4);
      const float dl = d * static_cast<float>(ls - 32);
      const float* xp = xm + static_cast<size_t>(b) * 256u + sub * 32 +
                        (hi ? 16 : 0) + jstart;
      const uint32_t qw0 = *reinterpret_cast<const uint32_t*>(qs);
      const uint32_t qw1 = *reinterpret_cast<const uint32_t*>(qs + 4);
      const float4 xa = *reinterpret_cast<const float4*>(xp);
      const float4 xb = *reinterpret_cast<const float4*>(xp + 4);
#define KLLM_IQ4XS_STEP(W, J, X) \
      do { \
        const uint8_t q = static_cast<uint8_t>(((W) >> (8 * (J))) & 0xffu); \
        const int nib = hi ? (q >> 4) : (q & 0xf); \
        const float v = __shfl_sync(0xffffffffu, tval, nib); \
        acc += (dl * v) * (X); \
      } while (0)
      KLLM_IQ4XS_STEP(qw0, 0, xa.x);
      KLLM_IQ4XS_STEP(qw0, 1, xa.y);
      KLLM_IQ4XS_STEP(qw0, 2, xa.z);
      KLLM_IQ4XS_STEP(qw0, 3, xa.w);
      KLLM_IQ4XS_STEP(qw1, 0, xb.x);
      KLLM_IQ4XS_STEP(qw1, 1, xb.y);
      KLLM_IQ4XS_STEP(qw1, 2, xb.z);
      KLLM_IQ4XS_STEP(qw1, 3, xb.w);
#undef KLLM_IQ4XS_STEP
    }
    for (int off = 16; off > 0; off >>= 1)
      acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
    if (lane == 0) y[static_cast<size_t>(m) * N + r] = acc;
  }
}

__global__ void kllm_iq_gemv_subwarp(const uint8_t* __restrict__ W,
                                     const float* __restrict__ x,
                                     float* __restrict__ y, int N, int K, int count,
                                     int qtype, const uint8_t* __restrict__ aux,
                                     const uint8_t* __restrict__ ksigns,
                                     KllmGroupOffs offs) {
  const int nb = K / 256;
  if (nb <= 0 || N <= 0 || count <= 0) return;
  int G = 1;
  while (G < nb && G < 32) G <<= 1;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int sub = tid / G;
  const int nsub = (gridDim.x * blockDim.x) / G;
  const int lane = tid & (G - 1);
  const int warp_lane = threadIdx.x & 31;
  const unsigned mask = (G == 32) ? 0xffffffffu
                                  : (((1u << G) - 1u) << (warp_lane & ~(G - 1)));
  const int B = kllm_iq_block_bytes(qtype);
  const int total = N * count;
  for (int idx = sub; idx < total; idx += nsub) {
    const int m = idx / N;
    const int r = idx - m * N;
    const uint8_t* Wm = W + offs.w_off[m];
    const float* xm = (const float*)((const uint8_t*)x + offs.x_off[m]);
    const uint8_t* row = Wm + (size_t)r * (size_t)nb * (size_t)B;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += G) {
      acc = __fadd_rn(
          acc, kllm_iq_block_dot(qtype, row + (size_t)b * (size_t)B,
                                 xm + (size_t)b * 256, aux, ksigns));
    }
    for (int off = G >> 1; off > 0; off >>= 1) {
      acc = __fadd_rn(acc, __shfl_down_sync(mask, acc, off, G));
    }
    if (lane == 0) y[(size_t)m * (size_t)N + r] = acc;
  }
}
#endif




struct KllmIq4Lane {
  float dl;
  uint32_t w0;
  uint32_t w1;
};

__device__ __forceinline__ KllmIq4Lane kllm_iq4xs_lane(const uint8_t* blk, int sub,
                                                        int hi, int jstart) {
  // Header is d(f16) | sh(u16) | scales(4 bytes), and every row is 136-byte
  // (8-byte) aligned, so one 64-bit load replaces five byte/half loads.
  const uint2 hdr = *reinterpret_cast<const uint2*>(blk);
  const float d = qk_h2f(static_cast<uint16_t>(hdr.x & 0xffffu));
  const uint32_t sh = hdr.x >> 16;
  const uint32_t sl = hdr.y >> (8 * (sub >> 1) + 4 * (sub & 1));
  const int ls = static_cast<int>(sl & 0xf) |
                 (static_cast<int>((sh >> (2 * sub)) & 3) << 4);
  KllmIq4Lane out;
  out.dl = d * static_cast<float>(ls - 32);
  const uint8_t* qs = blk + 8 + sub * 16 + jstart;
  const uint2 qw = *reinterpret_cast<const uint2*>(qs);
  out.w0 = qw.x;
  out.w1 = qw.y;
  return out;
}

#define KLLM_IQ4XS_ACC(ACC, W, J, X, DL, TVAL, HI) \
  do { \
    const uint8_t qb = static_cast<uint8_t>(((W) >> (8 * (J))) & 0xffu); \
    const int nib = (HI) ? (qb >> 4) : (qb & 0xf); \
    const float v = __shfl_sync(0xffffffffu, (TVAL), nib); \
    (ACC) += ((DL) * v) * (X); \
  } while (0)

__global__ void kllm_iq4xs_gemv_warp2(const uint8_t* __restrict__ W,
                                      const float* __restrict__ x,
                                      float* __restrict__ y, int N, int K,
                                      const uint8_t* __restrict__ kv) {
  const int nb = K / 256;
  if (nb <= 0 || N <= 0) return;
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int r0 = warp * 2;
  if (r0 >= N) return;
  const int sub = lane >> 2;
  const int qtr = lane & 3;
  const int hi = qtr >> 1;
  const int jstart = (qtr & 1) * 8;
  const float tval = static_cast<float>(reinterpret_cast<const int8_t*>(kv)[lane & 15]);
  const uint8_t* row0 = W + static_cast<size_t>(r0) * nb * 136u;
  const int r1 = r0 + 1;
  if (r1 >= N) {
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
      const KllmIq4Lane q = kllm_iq4xs_lane(row0 + static_cast<size_t>(b) * 136u,
                                            sub, hi, jstart);
      const float* xp = x + static_cast<size_t>(b) * 256u + sub * 32 +
                        (hi ? 16 : 0) + jstart;
      const float4 xa = *reinterpret_cast<const float4*>(xp);
      const float4 xb = *reinterpret_cast<const float4*>(xp + 4);
      KLLM_IQ4XS_ACC(acc, q.w0, 0, xa.x, q.dl, tval, hi);
      KLLM_IQ4XS_ACC(acc, q.w0, 1, xa.y, q.dl, tval, hi);
      KLLM_IQ4XS_ACC(acc, q.w0, 2, xa.z, q.dl, tval, hi);
      KLLM_IQ4XS_ACC(acc, q.w0, 3, xa.w, q.dl, tval, hi);
      KLLM_IQ4XS_ACC(acc, q.w1, 0, xb.x, q.dl, tval, hi);
      KLLM_IQ4XS_ACC(acc, q.w1, 1, xb.y, q.dl, tval, hi);
      KLLM_IQ4XS_ACC(acc, q.w1, 2, xb.z, q.dl, tval, hi);
      KLLM_IQ4XS_ACC(acc, q.w1, 3, xb.w, q.dl, tval, hi);
    }
    for (int off = 16; off > 0; off >>= 1)
      acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
    if (lane == 0) y[r0] = acc;
    return;
  }
  const uint8_t* row1 = row0 + static_cast<size_t>(nb) * 136u;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const size_t boff = static_cast<size_t>(b) * 136u;
    const KllmIq4Lane q0 = kllm_iq4xs_lane(row0 + boff, sub, hi, jstart);
    const KllmIq4Lane q1 = kllm_iq4xs_lane(row1 + boff, sub, hi, jstart);
    const float* xp = x + static_cast<size_t>(b) * 256u + sub * 32 +
                      (hi ? 16 : 0) + jstart;
    const float4 xa = *reinterpret_cast<const float4*>(xp);
    const float4 xb = *reinterpret_cast<const float4*>(xp + 4);
    KLLM_IQ4XS_ACC(acc0, q0.w0, 0, xa.x, q0.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc0, q0.w0, 1, xa.y, q0.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc0, q0.w0, 2, xa.z, q0.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc0, q0.w0, 3, xa.w, q0.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc0, q0.w1, 0, xb.x, q0.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc0, q0.w1, 1, xb.y, q0.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc0, q0.w1, 2, xb.z, q0.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc0, q0.w1, 3, xb.w, q0.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc1, q1.w0, 0, xa.x, q1.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc1, q1.w0, 1, xa.y, q1.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc1, q1.w0, 2, xa.z, q1.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc1, q1.w0, 3, xa.w, q1.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc1, q1.w1, 0, xb.x, q1.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc1, q1.w1, 1, xb.y, q1.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc1, q1.w1, 2, xb.z, q1.dl, tval, hi);
    KLLM_IQ4XS_ACC(acc1, q1.w1, 3, xb.w, q1.dl, tval, hi);
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc0 = __fadd_rn(acc0, __shfl_down_sync(0xffffffffu, acc0, off));
    acc1 = __fadd_rn(acc1, __shfl_down_sync(0xffffffffu, acc1, off));
  }
  if (lane == 0) {
    y[r0] = acc0;
    y[r1] = acc1;
  }
}

#undef KLLM_IQ4XS_ACC


// Q5_K GEMV with the eight per-group scale/min pairs computed once per warp
// in lanes 0..7 and shared through a tiny per-warp buffer.  The unaided
// kernel unrolled the 6-bit scale decode across every lane; sharing keeps the
// same arithmetic and accumulation order while removing most of the ALU work.
__global__ void kllm_q5k_gemv_fast(const uint8_t* __restrict__ W,
                                   const float* __restrict__ x,
                                   float* __restrict__ y, int N, int K) {
  if (K <= 0 || K % 256) return;
  __shared__ float sm[4][16];
  const int nb = K / 256;
  const int lane = threadIdx.x & 31;
  const int lwarp = threadIdx.x >> 5;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= N) return;
  const uint8_t* row = W + static_cast<size_t>(warp) * nb * 176;
  float sum = 0.0f;
  for (int b = 0; b < nb; b++) {
    const uint8_t* block = row + static_cast<size_t>(b) * 176;
    const uint4 h = *reinterpret_cast<const uint4*>(block);
    const float d = qk_h2f_hw(h.x);
    const float dmin = qk_h2f_hw(h.x >> 16);
    const unsigned high = block[16 + lane];
    if (lane < 8) {
      float s, m;
      qk_scale_min_w(h.y, h.z, h.w, lane, &s, &m);
      sm[lwarp][2 * lane] = d * s;
      sm[lwarp][2 * lane + 1] = dmin * m;
    }
    __syncwarp();
    const float* v = x + b * 256 + lane;
#pragma unroll
    for (int pair = 0; pair < 4; pair++) {
      const unsigned low = block[48 + pair * 32 + lane];
#pragma unroll
      for (int hp = 0; hp < 2; hp++) {
        const int group = pair * 2 + hp;
        const float sc0 = sm[lwarp][2 * group];
        const float sc1 = sm[lwarp][2 * group + 1];
        const unsigned q = ((low >> (hp * 4)) & 15) |
                           (((high >> group) & 1) << 4);
        sum += (sc0 * (float)q - sc1) * v[group * 32];
      }
    }
  }
  for (int offset = 16; offset; offset /= 2)
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  if (lane == 0) y[warp] = sum;
}





// Fused Q8_0 down projection + hc_lo_post epilogue: one warp per output row
// applies the same post transform directly to the row result.
__global__ void kllm_q8_down_post(const uint8_t* __restrict__ W,
                                  const float* __restrict__ x,
                                  float* __restrict__ y, int N, int K,
                                  int n_lo, float scale) {
  if (K <= 0 || K % 32) return;
  const int nb = K / 32;
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (warp >= N) return;
  const int col = (lane & 7) * 4;
  const uint8_t* row = W + static_cast<size_t>(warp) * nb * 34;
  float sum = 0.0f;
  for (int b = lane / 8; b < nb; b += 4) {
    const uint8_t* block = row + static_cast<size_t>(b) * 34;
    const char2* q = reinterpret_cast<const char2*>(block + 2 + col);
    const char2 a = q[0], c = q[1];
    const float4 v = *reinterpret_cast<const float4*>(x + b * 32 + col);
    const float dot = a.x * v.x + a.y * v.y + c.x * v.z + c.y * v.w;
    sum += qk_h2f_hw(qk_rd16(block)) * dot;
  }
  for (int offset = 16; offset; offset /= 2)
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  if (lane == 0) {
    if (warp < n_lo) {
      const float v = sum * scale;
      y[warp] = v / (1.0f + expf(-v));
    } else {
      y[warp] = sum * scale;
    }
  }
}

// Fused Q8_0 up projection + hc_mix for hc==4: one warp computes the four
// streams at one embedding column, shares the activation load, and reduces
// straight into the mixed output row.
#define KLLM_HC_UP_ROW(DST, ROW, V) \
  do { \
    const uint8_t* blk = (ROW) + static_cast<size_t>(b) * 34; \
    const char2* q = reinterpret_cast<const char2*>(blk + 2 + col); \
    const char2 a = q[0], c = q[1]; \
    const float dot = a.x * (V).x + a.y * (V).y + c.x * (V).z + c.y * (V).w; \
    (DST) += qk_h2f_hw(qk_rd16(blk)) * dot; \
  } while (0)

__global__ void kllm_hc_up_mix_q8(const uint8_t* __restrict__ W,
                                  const float* __restrict__ x,
                                  const float* __restrict__ xn,
                                  float* __restrict__ out, int n_embd, int K,
                                  float scale) {
  if (K <= 0 || K % 32) return;
  const int nb = K / 32;
  const int lane = threadIdx.x & 31;
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (i >= n_embd) return;
  const int col = (lane & 7) * 4;
  const int sub = lane / 8;
  const size_t row_bytes = static_cast<size_t>(nb) * 34;
  const uint8_t* r0 = W + static_cast<size_t>(i) * row_bytes;
  const uint8_t* r1 = r0 + static_cast<size_t>(n_embd) * row_bytes;
  const uint8_t* r2 = r1 + static_cast<size_t>(n_embd) * row_bytes;
  const uint8_t* r3 = r2 + static_cast<size_t>(n_embd) * row_bytes;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int b = sub; b < nb; b += 4) {
    const float4 v = *reinterpret_cast<const float4*>(x + b * 32 + col);
    KLLM_HC_UP_ROW(s0, r0, v);
    KLLM_HC_UP_ROW(s1, r1, v);
    KLLM_HC_UP_ROW(s2, r2, v);
    KLLM_HC_UP_ROW(s3, r3, v);
  }
  for (int offset = 16; offset; offset /= 2) {
    s0 += __shfl_down_sync(0xffffffffu, s0, offset);
    s1 += __shfl_down_sync(0xffffffffu, s1, offset);
    s2 += __shfl_down_sync(0xffffffffu, s2, offset);
    s3 += __shfl_down_sync(0xffffffffu, s3, offset);
  }
  if (lane == 0) {
    const size_t i0 = static_cast<size_t>(i);
    const size_t i1 = i0 + static_cast<size_t>(n_embd);
    const size_t i2 = i1 + static_cast<size_t>(n_embd);
    const size_t i3 = i2 + static_cast<size_t>(n_embd);
    float acc = 0.0f;
    float g = 1.0f / (1.0f + expf(-s0));
    acc += xn[i0] * g;
    g = 1.0f / (1.0f + expf(-s1));
    acc += xn[i1] * g;
    g = 1.0f / (1.0f + expf(-s2));
    acc += xn[i2] * g;
    g = 1.0f / (1.0f + expf(-s3));
    acc += xn[i3] * g;
    out[i] = acc * scale;
  }
}
#undef KLLM_HC_UP_ROW

}  // extern "C"
