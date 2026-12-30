#include <stdint.h>
#include <stddef.h>

#ifndef KUDA_SIM
#define NV4_OMMA(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb) do { \
    uint16_t _z = 0; \
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, {%14}, {%15,%16}, {%17}, {%18,%19};" \
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) \
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), \
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f), \
          "r"(sfa), "h"(_z), "h"(_z), "r"(sfb), "h"(_z), "h"(_z)); \
} while (0)

__global__ void nvfp4_decode_ffn_q(const uint8_t *Wg, const uint8_t *Wu,
                                   const uint32_t *qgate, uint32_t *Qh,
                                   int n_tiles)
{
    const int nb = 32;
    const int tid = (int)threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int bwoff = t ? (2 + 2 * t) : 0;
    for (int tt = 0; tt < n_tiles; ++tt) {
    const int tile = (int)blockIdx.x * n_tiles + tt;
    if (tile >= 512)
        break;
    const int rbase = tile * 16;
    const uint8_t *Agb = Wg + (size_t)tile * (size_t)nb * 576u +
                         (size_t)w * 576u;
    const uint8_t *Aub = Wu + (size_t)tile * (size_t)nb * 576u +
                         (size_t)w * 576u;
    const uint8_t *Agp = Agb + (size_t)lane * 16;
    const uint8_t *Aup = Aub + (size_t)lane * 16;
    const uint8_t *Asf_g = Agb + 512 + (size_t)(g + ((t & 1) << 3)) * 4;
    const uint8_t *Asf_u = Aub + 512 + (size_t)(g + ((t & 1) << 3)) * 4;
    int bwi = w * 10 + bwoff;
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    __shared__ float red[4 * 2 * 128];
    __shared__ __align__(16) float hbuf[16];
    for (int it = 0; it < nb; it += 4) {
        uint4 av = *(const uint4 *)(Agp);
        uint4 uv = *(const uint4 *)(Aup);
        uint32_t sfa = *(const uint32_t *)(Asf_g);
        uint32_t sfu = *(const uint32_t *)(Asf_u);
        uint32_t bf0 = qgate[bwi];
        uint32_t bf1 = qgate[bwi + 1];
        uint32_t sfb = qgate[bwi + 2];
        sfa &= 0x7f7f7f7fu;
        sfu &= 0x7f7f7f7fu;
        sfb &= 0x7f7f7f7fu;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        NV4_OMMA(q0, q1, q2, q3, av.x, av.y, av.z, av.w, bf0, bf1, sfa, sfb);
        ag0 += q0; ag1 += q1; ag2 += q2; ag3 += q3;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        NV4_OMMA(p0, p1, p2, p3, uv.x, uv.y, uv.z, uv.w, bf0, bf1, sfu, sfb);
        au0 += p0; au1 += p1; au2 += p2; au3 += p3;
        Agp += 2304; Aup += 2304; Asf_g += 2304; Asf_u += 2304; bwi += 40;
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
        if (col == 0)
            hbuf[row] = sv * usum;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t sb, w0, w1;
        float4 qa = make_float4(hbuf[0], hbuf[1], hbuf[2], hbuf[3]);
        float4 qb = make_float4(hbuf[4], hbuf[5], hbuf[6], hbuf[7]);
        float4 qc = make_float4(hbuf[8], hbuf[9], hbuf[10], hbuf[11]);
        float4 qd = make_float4(hbuf[12], hbuf[13], hbuf[14], hbuf[15]);
        nvfp4_quant_sub4(qa, qb, qc, qd, &sb, &w0, &w1);
        int q = rbase >> 6;
        int kb = (rbase >> 4) & 3;
        uint32_t *dst = Qh + q * 10;
        uint32_t di = (uint32_t)((kb & 1) * 6 + (kb >> 1));
        dst[di] = w0;
        dst[di + ((kb & 1) ? 2u : 4u)] = w1;
        atomicAdd(&dst[2], (uint32_t)(sb & 127u) << (8 * kb));
    }
    __syncthreads();
    }
}

__global__ void nvfp4_decode_down_q(const uint8_t *W, const uint8_t *Qh,
                                   const float *xmid, float *x)
{
    const int nb = 128;
    const int tid = (int)threadIdx.x;
    const int w = tid >> 5;
    const int nw = (int)(blockDim.x >> 5);
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int rbase = (int)blockIdx.x * 16;
    const uint8_t *Abase = W + ((size_t)blockIdx.x * (size_t)nb +
                                (size_t)w) * 576u;
    const uint8_t *Aptr = Abase + (size_t)lane * 16;
    const uint8_t *Asf = Abase + 512 + (size_t)(g + ((t & 1) << 3)) * 4;
    const uint8_t *Bp = Qh + (size_t)w * 40u +
                        (t ? (size_t)(8 + t * 8) : 0u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    __shared__ float red[16 * 128];
    for (int kb = w; kb < nb; kb += nw) {
        uint4 av = *(const uint4 *)(Aptr);
        uint32_t sfa = *(const uint32_t *)(Asf);
        uint2 bv = *(const uint2 *)(Bp);
        uint32_t sfb = *(const uint32_t *)(Bp + 8);
        sfa &= 0x7f7f7f7fu;
        sfb &= 0x7f7f7f7fu;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        NV4_OMMA(q0, q1, q2, q3, av.x, av.y, av.z, av.w,
                 bv.x, bv.y, sfa, sfb);
        a0 += q0; a1 += q1; a2 += q2; a3 += q3;
        Aptr += (size_t)nw * 576u;
        Asf += (size_t)nw * 576u;
        Bp += (size_t)nw * 40u;
    }
    red[w * 128 + lane * 4 + 0] = a0;
    red[w * 128 + lane * 4 + 1] = a1;
    red[w * 128 + lane * 4 + 2] = a2;
    red[w * 128 + lane * 4 + 3] = a3;
    __syncthreads();
    if (tid < 128) {
        int idx = tid;
        int ln = idx >> 2;
        int jj = idx & 3;
        int row = (ln >> 2) + ((jj >> 1) << 3);
        int col = ((ln & 3) << 1) + (jj & 1);
        float v = 0.0f;
        for (int ww = 0; ww < nw; ++ww)
            v += red[ww * 128 + idx];
        if (col == 0 && rbase + row < 2048)
            x[rbase + row] = v + xmid[rbase + row];
    }
}

__global__ void __launch_bounds__(512) nvfp4_dec_addnorm_q(
    const float *a, const float *b, float *dst, const float *gamma,
    uint32_t *Q, float eps, uint32_t *Qhclear, int clear_n)
{
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    if (clear_n > 0 && tid < clear_n)
        Qhclear[tid * 10 + 2] = 0u;
    __shared__ float red[16];
    float4 av = ((const float4 *)a)[tid];
    float4 bv = ((const float4 *)b)[tid];
    float4 w = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
    ((float4 *)dst)[tid] = w;
    float ss = (w.x * w.x + w.y * w.y) + (w.z * w.z + w.w * w.w);
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 16; ++i)
        tot += red[i];
    float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    float4 g = ((const float4 *)gamma)[tid];
    float4 yn = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                            w.z * inv * g.z, w.w * inv * g.w);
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
    uint32_t kb = ((uint32_t)tid >> 2) & 3u;
    uint32_t blk = (uint32_t)tid >> 4;
    if (m < 2u) {
        uint32_t bb0 = c0 | (d0 << 4);
        uint32_t bb1 = c1 | (d1 << 4);
        uint32_t bb2 = c2 | (d2 << 4);
        uint32_t bb3 = c3 | (d3 << 4);
        uint32_t ww = (bb0 & 255u) | ((bb1 & 255u) << 8) |
                      ((bb2 & 255u) << 16) | ((bb3 & 255u) << 24);
        uint32_t di = (kb & 1u) * 6u + (kb >> 1);
        uint32_t wsq = (m == 0u) ? 0u : ((kb & 1u) ? 2u : 4u);
        Q[(size_t)blk * 10 + di + wsq] = ww;
    }
    uint32_t s1 = __shfl_down_sync(0xffffffffu, sb, 4);
    uint32_t s2 = __shfl_down_sync(0xffffffffu, sb, 8);
    uint32_t s3 = __shfl_down_sync(0xffffffffu, sb, 12);
    if (m == 0u && kb == 0u) {
        Q[(size_t)blk * 10 + 2] = (sb & 127u) | ((s1 & 127u) << 8) |
                                  ((s2 & 127u) << 16) | ((s3 & 127u) << 24);
    }
}

__global__ void __launch_bounds__(512) nvfp4_dec_norm_q(
    const float *x, const float *gamma, uint32_t *Q, float eps)
{
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    __shared__ float red[16];
    float4 v = ((const float4 *)x)[tid];
    float ss = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    for (int o = 16; o; o >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 16; ++i)
        tot += red[i];
    float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    float4 g = ((const float4 *)gamma)[tid];
    float4 yn = make_float4(v.x * inv * g.x, v.y * inv * g.y,
                            v.z * inv * g.z, v.w * inv * g.w);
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
    uint32_t kb = ((uint32_t)tid >> 2) & 3u;
    uint32_t blk = (uint32_t)tid >> 4;
    if (m < 2u) {
        uint32_t bb0 = c0 | (d0 << 4);
        uint32_t bb1 = c1 | (d1 << 4);
        uint32_t bb2 = c2 | (d2 << 4);
        uint32_t bb3 = c3 | (d3 << 4);
        uint32_t ww = (bb0 & 255u) | ((bb1 & 255u) << 8) |
                      ((bb2 & 255u) << 16) | ((bb3 & 255u) << 24);
        uint32_t di = (kb & 1u) * 6u + (kb >> 1);
        uint32_t wsq = (m == 0u) ? 0u : ((kb & 1u) ? 2u : 4u);
        Q[(size_t)blk * 10 + di + wsq] = ww;
    }
    uint32_t s1 = __shfl_down_sync(0xffffffffu, sb, 4);
    uint32_t s2 = __shfl_down_sync(0xffffffffu, sb, 8);
    uint32_t s3 = __shfl_down_sync(0xffffffffu, sb, 12);
    if (m == 0u && kb == 0u) {
        Q[(size_t)blk * 10 + 2] = (sb & 127u) | ((s1 & 127u) << 8) |
                                  ((s2 & 127u) << 16) | ((s3 & 127u) << 24);
    }
}

__global__ void nvfp4_decode_qkv_omma(
    const uint8_t *Wq, const uint8_t *Wk, const uint8_t *Wv,
    const uint32_t *Xq, float *qout, float *krow, float *vrow,
    const float *ropecs, int pos)
{
    const int nb = 32;
    const int tile = (int)blockIdx.x;
    const uint8_t *W;
    float *out;
    int rowlocal, do_rope, mat_tile;
    if (tile < 128) {
        W = Wq; out = qout; rowlocal = tile * 16; do_rope = 1; mat_tile = tile;
    } else if (tile < 160) {
        int kt = tile - 128;
        W = Wk; out = krow; rowlocal = kt * 16; do_rope = 1; mat_tile = kt;
    } else {
        int vt = tile - 160;
        W = Wv; out = vrow; rowlocal = vt * 16; do_rope = 0; mat_tile = vt;
    }
    const int tid = (int)threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int bwoff = t ? (2 + 2 * t) : 0;
    const uint8_t *Ab = W + ((size_t)mat_tile * (size_t)nb + (size_t)w) * 576u;
    const uint8_t *Ap = Ab + (size_t)lane * 16;
    const uint8_t *As = Ab + 512 + (size_t)(g + ((t & 1) << 3)) * 4;
    int bwi = w * 10 + bwoff;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    __shared__ float red[4 * 128];
    __shared__ float sbuf[16];
    for (int it = 0; it < nb; it += 4) {
        uint4 av = *(const uint4 *)(Ap);
        uint32_t sfa = *(const uint32_t *)(As);
        uint32_t bf0 = Xq[bwi];
        uint32_t bf1 = Xq[bwi + 1];
        uint32_t sfb = Xq[bwi + 2];
        sfa &= 0x7f7f7f7fu;
        sfb &= 0x7f7f7f7fu;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        NV4_OMMA(q0, q1, q2, q3, av.x, av.y, av.z, av.w, bf0, bf1, sfa, sfb);
        a0 += q0; a1 += q1; a2 += q2; a3 += q3;
        Ap += 2304; As += 2304; bwi += 40;
    }
    red[w * 128 + lane * 4 + 0] = a0;
    red[w * 128 + lane * 4 + 1] = a1;
    red[w * 128 + lane * 4 + 2] = a2;
    red[w * 128 + lane * 4 + 3] = a3;
    __syncthreads();
    if (tid < 128) {
        int idx = tid;
        int ln = idx >> 2;
        int jj = idx & 3;
        int row = (ln >> 2) + ((jj >> 1) << 3);
        int col = ((ln & 3) << 1) + (jj & 1);
        if (col == 0) {
            float v = (red[0 * 128 + idx] + red[1 * 128 + idx]) +
                      (red[2 * 128 + idx] + red[3 * 128 + idx]);
            if (do_rope)
                sbuf[row] = v;
            else
                out[rowlocal + row] = v;
        }
    }
    __syncthreads();
    if (do_rope && tid < 8) {
        int r = 2 * tid;
        int j = ((rowlocal + r) & 63) >> 1;
        const float *cs = ropecs + (size_t)pos * 64;
        float c = cs[j];
        float sn = cs[32 + j];
        float x0 = sbuf[r];
        float x1 = sbuf[r + 1];
        out[rowlocal + r] = x0 * c - x1 * sn;
        out[rowlocal + r + 1] = x0 * sn + x1 * c;
    }
}

#undef NV4_OMMA

#endif
