/* amdgpu_shim.h - CUDA C surface for the kudacc gfx1151 (clang HIP) backend.
 * Forced-included before the CUDA TU; all headers in this directory route here. */
#ifndef KUDA_AMDGPU_SHIM_H
#define KUDA_AMDGPU_SHIM_H

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __managed__ __attribute__((managed))
#define __forceinline__ __attribute__((always_inline)) inline
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)
#define __restrict__ __restrict

typedef __INT8_TYPE__ int8_t;
typedef __UINT8_TYPE__ uint8_t;
typedef __INT16_TYPE__ int16_t;
typedef __UINT16_TYPE__ uint16_t;
typedef __INT32_TYPE__ int32_t;
typedef __UINT32_TYPE__ uint32_t;
typedef __INT64_TYPE__ int64_t;
typedef __UINT64_TYPE__ uint64_t;
typedef __INTPTR_TYPE__ intptr_t;
typedef __UINTPTR_TYPE__ uintptr_t;
typedef __SIZE_TYPE__ size_t;
typedef __PTRDIFF_TYPE__ ptrdiff_t;

#define INT8_MIN (-128)
#define INT16_MIN (-32768)
#define INT32_MIN (-2147483647 - 1)
#define INT64_MIN (-9223372036854775807LL - 1)
#define INT8_MAX 127
#define INT16_MAX 32767
#define INT32_MAX 2147483647
#define INT64_MAX 9223372036854775807LL
#define UINT8_MAX 255
#define UINT16_MAX 65535
#define UINT32_MAX 4294967295U
#define UINT64_MAX 18446744073709551615ULL
#define SIZE_MAX UINT64_MAX
#define NULL 0

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif
#ifndef NAN
#define NAN (__builtin_nanf(""))
#endif

typedef struct __attribute__((aligned(8)))  { float x, y; } float2;
typedef struct __attribute__((aligned(16))) { float x, y, z, _pad; } float3;
typedef struct __attribute__((aligned(16))) { float x, y, z, w; } float4;
typedef struct __attribute__((aligned(8)))  { int32_t x, y; } int2;
typedef struct __attribute__((aligned(16))) { int32_t x, y, z, _pad; } int3;
typedef struct __attribute__((aligned(16))) { int32_t x, y, z, w; } int4;
typedef struct __attribute__((aligned(8)))  { uint32_t x, y; } uint2;
typedef struct __attribute__((aligned(16))) { uint32_t x, y, z, _pad; } uint3;
typedef struct __attribute__((aligned(16))) { uint32_t x, y, z, w; } uint4;
typedef struct __attribute__((aligned(2)))  { int8_t x, y; } char2;
typedef struct __attribute__((aligned(4)))  { int8_t x, y, z, _pad; } char3;
typedef struct __attribute__((aligned(4)))  { int8_t x, y, z, w; } char4;
typedef struct __attribute__((aligned(2)))  { uint8_t x, y; } uchar2;
typedef struct __attribute__((aligned(4)))  { uint8_t x, y, z, _pad; } uchar3;
typedef struct __attribute__((aligned(4)))  { uint8_t x, y, z, w; } uchar4;
typedef struct __attribute__((aligned(4)))  { int16_t x, y; } short2;
typedef struct __attribute__((aligned(8)))  { int16_t x, y, z, _pad; } short3;
typedef struct __attribute__((aligned(8)))  { int16_t x, y, z, w; } short4;
typedef struct __attribute__((aligned(4)))  { uint16_t x, y; } ushort2;
typedef struct __attribute__((aligned(8)))  { uint16_t x, y, z, _pad; } ushort3;
typedef struct __attribute__((aligned(8)))  { uint16_t x, y, z, w; } ushort4;

static inline __device__ float4 make_float4(float x, float y, float z, float w) {
    float4 r = { x, y, z, w }; return r;
}
static inline __device__ uint2 make_uint2(uint32_t x, uint32_t y) {
    uint2 r = { x, y }; return r;
}
static inline __device__ uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    uint4 r = { x, y, z, w }; return r;
}
static inline __device__ float2 make_float2(float x, float y) {
    float2 r = { x, y }; return r;
}

typedef _Float16 half;
typedef _Float16 __half;
typedef struct __attribute__((aligned(4))) { _Float16 x, y; } half2;
typedef half2 __half2;

static inline __device__ float __half2float(__half h) { return (float)h; }
static inline __device__ __half __float2half(float f) { return (__half)f; }
static inline __device__ __half __float2half_rn(float f) { return (__half)f; }
static inline __device__ __half __ushort_as_half(unsigned short u) {
    __half h; __builtin_memcpy(&h, &u, 2); return h;
}
static inline __device__ unsigned short __half_as_ushort(__half h) {
    unsigned short u; __builtin_memcpy(&u, &h, 2); return u;
}
static inline __device__ float2 __half22float2(__half2 h) {
    float2 r = { (float)h.x, (float)h.y }; return r;
}
static inline __device__ __half2 __float22half2_rn(float2 f) {
    __half2 r; r.x = (__half)f.x; r.y = (__half)f.y; return r;
}
static inline __device__ __half2 __float2half2_rn(float f) {
    __half2 r; r.x = (__half)f; r.y = (__half)f; return r;
}
static inline __device__ __half2 __halves2half2(__half a, __half b) {
    __half2 r; r.x = a; r.y = b; return r;
}
static inline __device__ float __low2float(__half2 h) { return (float)h.x; }
static inline __device__ float __high2float(__half2 h) { return (float)h.y; }
static inline __device__ __half __low2half(__half2 h) { return h.x; }
static inline __device__ __half __high2half(__half2 h) { return h.y; }
static inline __device__ __half2 __hadd2(__half2 a, __half2 b) { __half2 r; r.x = a.x + b.x; r.y = a.y + b.y; return r; }
static inline __device__ __half2 __hsub2(__half2 a, __half2 b) { __half2 r; r.x = a.x - b.x; r.y = a.y - b.y; return r; }
static inline __device__ __half2 __hmul2(__half2 a, __half2 b) { __half2 r; r.x = a.x * b.x; r.y = a.y * b.y; return r; }
static inline __device__ __half2 __hfma2(__half2 a, __half2 b, __half2 c) { __half2 r; r.x = a.x * b.x + c.x; r.y = a.y * b.y + c.y; return r; }
static inline __device__ __half2 __hneg2(__half2 a) { __half2 r; r.x = -a.x; r.y = -a.y; return r; }
static inline __device__ __half __hadd(__half a, __half b) { return a + b; }
static inline __device__ __half __hsub(__half a, __half b) { return a - b; }
static inline __device__ __half __hmul(__half a, __half b) { return a * b; }
static inline __device__ __half __hfma(__half a, __half b, __half c) { return a * b + c; }

/* CUDA coordinate builtins */
struct __kuda_uint3 { unsigned x, y, z; };
static inline __device__ struct __kuda_uint3 __kuda_threadIdx(void) {
    struct __kuda_uint3 r = { __builtin_amdgcn_workitem_id_x(),
        __builtin_amdgcn_workitem_id_y(), __builtin_amdgcn_workitem_id_z() };
    return r;
}
static inline __device__ struct __kuda_uint3 __kuda_blockIdx(void) {
    struct __kuda_uint3 r = { __builtin_amdgcn_workgroup_id_x(),
        __builtin_amdgcn_workgroup_id_y(), __builtin_amdgcn_workgroup_id_z() };
    return r;
}
static inline __device__ struct __kuda_uint3 __kuda_blockDim(void) {
    struct __kuda_uint3 r = { __builtin_amdgcn_workgroup_size_x(),
        __builtin_amdgcn_workgroup_size_y(), __builtin_amdgcn_workgroup_size_z() };
    return r;
}
static inline __device__ struct __kuda_uint3 __kuda_gridDim(void) {
    struct __kuda_uint3 r = {
        __builtin_amdgcn_grid_size_x() / __builtin_amdgcn_workgroup_size_x(),
        __builtin_amdgcn_grid_size_y() / __builtin_amdgcn_workgroup_size_y(),
        __builtin_amdgcn_grid_size_z() / __builtin_amdgcn_workgroup_size_z() };
    return r;
}
#define threadIdx (__kuda_threadIdx())
#define blockIdx  (__kuda_blockIdx())
#define blockDim  (__kuda_blockDim())
#define gridDim   (__kuda_gridDim())
#define warpSize  32

static inline __device__ void __syncthreads(void) {
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup");
}
static inline __device__ void __syncwarp(void) { __builtin_amdgcn_wave_barrier(); }
static inline __device__ void __threadfence(void) {
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "agent");
}

static inline __device__ uint32_t __kuda_lane(void) {
    return (uint32_t)__builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
}
template <typename T> static inline __device__ T __kuda_bits_as(const void *p) {
    T v; __builtin_memcpy(&v, p, sizeof(T)); return v;
}
static inline __device__ uint32_t __kuda_f2u(float f) {
    return __kuda_bits_as<uint32_t>(&f);
}
static inline __device__ float __kuda_u2f(uint32_t u) {
    return __kuda_bits_as<float>(&u);
}
static inline __device__ uint32_t __kuda_shfl4(uint32_t u, int src) {
    return __builtin_amdgcn_ds_bpermute(src << 2, u);
}
static inline __device__ uint64_t __kuda_shfl8(uint64_t u, int src) {
    uint32_t lo = (uint32_t)u, hi = (uint32_t)(u >> 32);
    lo = __kuda_shfl4(lo, src);
    hi = __kuda_shfl4(hi, src);
    return ((uint64_t)hi << 32) | lo;
}
static inline __device__ float __kuda_shfl_from(float var, int src) {
    uint32_t u; __builtin_memcpy(&u, &var, 4);
    u = __kuda_shfl4(u, src);
    float r; __builtin_memcpy(&r, &u, 4); return r;
}
static inline __device__ int __kuda_shfl_from(int var, int src) {
    uint32_t u; __builtin_memcpy(&u, &var, 4);
    u = __kuda_shfl4(u, src);
    int r; __builtin_memcpy(&r, &u, 4); return r;
}
static inline __device__ unsigned __kuda_shfl_from(unsigned var, int src) {
    return __kuda_shfl4(var, src);
}
static inline __device__ long long __kuda_shfl_from(long long var, int src) {
    uint64_t u; __builtin_memcpy(&u, &var, 8);
    u = __kuda_shfl8(u, src);
    long long r; __builtin_memcpy(&r, &u, 8); return r;
}
static inline __device__ unsigned long long __kuda_shfl_from(unsigned long long var, int src) {
    uint64_t u; __builtin_memcpy(&u, &var, 8);
    u = __kuda_shfl8(u, src);
    unsigned long long r; __builtin_memcpy(&r, &u, 8); return r;
}
template <typename T>
static inline __device__ T __shfl_sync(unsigned mask, T var, int srcLane, int width = 32) {
    (void)mask;
    int lane = (int)__kuda_lane();
    int base = lane & ~(width - 1);
    int src = base | (srcLane & (width - 1));
    return __kuda_shfl_from(var, src);
}
template <typename T>
static inline __device__ T __shfl_xor_sync(unsigned mask, T var, int laneMask, int width = 32) {
    (void)mask;
    int lane = (int)__kuda_lane();
    int base = lane & ~(width - 1);
    int src = base | ((lane ^ laneMask) & (width - 1));
    return __kuda_shfl_from(var, src);
}
template <typename T>
static inline __device__ T __shfl_down_sync(unsigned mask, T var, unsigned delta, int width = 32) {
    (void)mask;
    int lane = (int)__kuda_lane();
    int local = lane & (width - 1);
    int base = lane & ~(width - 1);
    int d = (int)delta;
    int in_range = d < width && local + d < width;
    int src_local = d < width ? ((local + d) & (width - 1)) : local;
    /* The bpermute must execute with every lane active: predicated-off source
     * lanes do not contribute their vdata.  Select the out-of-range case
     * after the unconditional permute instead of returning before it. */
    T r = __kuda_shfl_from(var, base | src_local);
    return in_range ? r : var;
}
template <typename T>
static inline __device__ T __shfl_up_sync(unsigned mask, T var, unsigned delta, int width = 32) {
    (void)mask;
    int lane = (int)__kuda_lane();
    int local = lane & (width - 1);
    int base = lane & ~(width - 1);
    int d = (int)delta;
    int in_range = d < width && local - d >= 0;
    int src_local = d < width ? ((local - d) & (width - 1)) : local;
    T r = __kuda_shfl_from(var, base | src_local);
    return in_range ? r : var;
}
static inline __device__ unsigned __ballot_sync(unsigned mask, int pred) {
    (void)mask;
    return (unsigned)__builtin_amdgcn_ballot_w64(pred);
}
static inline __device__ int __any_sync(unsigned mask, int pred) {
    return __ballot_sync(mask, pred) != 0;
}
static inline __device__ int __all_sync(unsigned mask, int pred) {
    return __ballot_sync(mask, pred) == 0xffffffffu;
}
static inline __device__ unsigned __activemask(void) {
    return (unsigned)__builtin_amdgcn_read_exec();
}

static inline __device__ int __float2int_rn(float x) {
    return (int)__builtin_rintf(x);
}
static inline __device__ uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r = 0;
    for (int i = 0; i < 4; i++) {
        uint32_t sel = (s >> (4 * i)) & 7u;
        uint32_t v = sel < 4 ? ((a >> (8 * sel)) & 0xffu)
                             : ((b >> (8 * (sel - 4))) & 0xffu);
        r |= v << (8 * i);
    }
    return r;
}
static inline __device__ int __float_as_int(float f) { return (int)__kuda_f2u(f); }
static inline __device__ unsigned int __float_as_uint(float f) { return __kuda_f2u(f); }
static inline __device__ float __int_as_float(int i) { return __kuda_u2f((uint32_t)i); }
static inline __device__ float __uint_as_float(unsigned int u) { return __kuda_u2f(u); }
static inline __device__ int __ffs(int x) { return __builtin_ctzg((unsigned)x, -1) + 1; }
static inline __device__ int __clz(int x) { return __builtin_clzg((unsigned)x, 32); }
static inline __device__ int __popc(unsigned x) { return __builtin_popcountg(x); }
static inline __device__ unsigned __brev(unsigned x) { return __builtin_bitreverse32(x); }

/* math */
static inline __device__ float fabsf(float x) { return __builtin_fabsf(x); }
static inline __device__ float sqrtf(float x) { return __builtin_sqrtf(x); }
static inline __device__ float rsqrtf(float x) { return 1.0f / __builtin_sqrtf(x); }
static inline __device__ float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
static inline __device__ float fminf(float a, float b) { return __builtin_fminf(a, b); }
static inline __device__ float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
static inline __device__ float floorf(float x) { return __builtin_floorf(x); }
static inline __device__ float ceilf(float x) { return __builtin_ceilf(x); }
static inline __device__ float truncf(float x) { return __builtin_truncf(x); }
static inline __device__ float roundf(float x) { return __builtin_roundf(x); }
static inline __device__ float copysignf(float x, float y) { return __builtin_copysignf(x, y); }
static inline __device__ float rintf(float x) { return __builtin_rintf(x); }

static inline __device__ float kuda_fast_expf(float x) {
    float xc = fminf(fmaxf(x, -88.02969f), 88.722839f);
    float t  = xc * 0x1.715476p+0f;
    float s  = t + 0x1.8p+23f;
    int32_t ki; __builtin_memcpy(&ki, &s, 4);
    ki -= 0x4b400000;
    float kf = s - 0x1.8p+23f;
    float r  = (xc - kf * 0x1.62e000p-1f) - kf * 0x1.0bfbe8p-15f;
    float p  = 1.0f + r * (1.0f + r * (0.5f + r * (0x1.555556p-3f +
               r * (0x1.555556p-5f + r * (0x1.111112p-7f + r * 0x1.6c16c2p-10f)))));
    uint32_t bits = (uint32_t)(ki + 127) << 23;
    float pow2k; __builtin_memcpy(&pow2k, &bits, 4);
    return p * pow2k;
}
static inline __device__ float kuda_fast_exp2f(float x) {
    return kuda_fast_expf(x * 0x1.62e430p-1f);
}
static inline __device__ float kuda_fast_log2f(float x) {
    uint32_t u; __builtin_memcpy(&u, &x, 4);
    int32_t e = ((int32_t)(u - 0x3f3504f3u)) >> 23;
    uint32_t mb = u - ((uint32_t)e << 23);
    float m; __builtin_memcpy(&m, &mb, 4);
    float y = (m - 1.0f) / (m + 1.0f);
    float y2 = y * y;
    float lnm = (2.0f * y) * (1.0f + y2 * (0x1.555556p-2f + y2 * (0x1.99999ap-3f + y2 * 0x1.249249p-3f)));
    return (float)e + lnm * 0x1.715476p+0f;
}
/* Bit-exact port of openlibm __ieee754_expf (the host libc expf) so that
 * device softmax matches the host route selection bit for bit.  FP
 * contraction is disabled inside this function only (the host x86-64 build
 * has no FMA), so no expression is fused into an FMA while the rest of the
 * kernels keep their normal fusion. */
#pragma clang fp contract(off)
static inline __device__ float kuda_exact_expf(float x) {
    /* every constant is a plain scalar (no volatile and no indexed local
     * array) so the whole function stays in registers; the AMDGPU backend
     * here provides no scratch ring, and any private_size > 0 makes the
     * launch fail with "unspecified launch failure" */
    const float one = 1.0f;
    const float huge = 1.0e+30f;
    const float o_threshold = 8.8721679688e+01f;  /* 0x42b17180 */
    const float u_threshold = -1.0397208405e+02f; /* 0xc2cff1b5 */
    const float ln2HI = 6.9314575195e-01f;
    const float ln2LO = 1.4286067653e-06f;
    const float invln2 = 1.4426950216e+00f;       /* 0x3fb8aa3b */
    const float P1 = 1.6666625440e-1f;            /*  0xaaaa8f.0p-26 */
    const float P2 = -2.7667332906e-3f;           /* -0xb55215.0p-32 */
    const float twom100 = 7.8886090522e-31f;      /* 2**-100 */

    float y, hi = 0.0f, lo = 0.0f, c, t, twopk;
    int32_t k = 0, xsb;
    uint32_t hx = __kuda_f2u(x);

    xsb = (int32_t)((hx >> 31) & 1u);
    hx &= 0x7fffffffu;

    if (hx >= 0x42b17218u) {                       /* |x| >= 88.721... */
        if (hx > 0x7f800000u)
            return x + x;                         /* NaN */
        if (hx == 0x7f800000u)
            return (xsb == 0) ? x : 0.0f;         /* exp(+-inf) */
        if (x > o_threshold) return huge * huge;
        if (x < u_threshold) return twom100 * twom100;
    }

    if (hx > 0x3eb17218u) {                       /* |x| > 0.5 ln2 */
        if (hx < 0x3f851592u) {                   /* |x| < 1.5 ln2 */
            float sgn = (xsb == 0) ? 1.0f : -1.0f;
            hi = x - sgn * ln2HI; lo = sgn * ln2LO; k = 1 - xsb - xsb;
        } else {
            float sgn = (xsb == 0) ? 1.0f : -1.0f;
            k = (int32_t)(invln2 * x + 0.5f * sgn);
            t = (float)k;
            hi = x - t * ln2HI;
            lo = t * ln2LO;
        }
        x = hi - lo;
    } else if (hx < 0x39000000u) {                /* |x| < 2**-14 */
        if (huge + x > one) return one + x;
    } else k = 0;

    t = x * x;
    {
        uint32_t tb;
        if (k >= -125)
            tb = 0x3f800000u + ((uint32_t)k << 23);
        else
            tb = 0x3f800000u + ((uint32_t)(k + 100) << 23);
        twopk = __kuda_u2f(tb);
    }
    c = x - t * (P1 + t * P2);
    if (k == 0) return one - ((x * c) / (c - 2.0f) - x);
    else y = one - ((lo - (x * c) / (2.0f - c)) - hi);
    if (k >= -125) {
        if (k == 128) return y * 2.0F * 0x1p127F;
        return y * twopk;
    } else {
        return y * twopk * twom100;
    }
}
#pragma clang fp contract(on)
static inline __device__ float expf(float x) { return kuda_exact_expf(x); }
static inline __device__ float exp2f(float x) { return kuda_fast_exp2f(x); }
static inline __device__ float exp10f(float x) { return kuda_fast_exp2f(x * 3.3219280948873623f); }
static inline __device__ float logf(float x) { return kuda_fast_log2f(x) * 0x1.62e430p-1f; }
static inline __device__ float log2f(float x) { return kuda_fast_log2f(x); }
static inline __device__ float log10f(float x) { return kuda_fast_log2f(x) * 0.3010299956639812f; }
static inline __device__ float powf(float a, float b) {
    if (a <= 0.0f) {
        if (a == 0.0f) return b == 0.0f ? 1.0f : (b > 0.0f ? 0.0f : INFINITY);
        return NAN;
    }
    return kuda_fast_exp2f(b * kuda_fast_log2f(a));
}
static inline __device__ float tanhf(float x) {
    float ax = fabsf(x);
    float e = kuda_fast_expf(-2.0f * ax);
    float y = (1.0f - e) / (1.0f + e);
    return copysignf(y, x);
}
static inline __device__ float sinf(float x) {
    float t = x * 0x1.45f306p-1f;
    float s = t + 0x1.8p+23f;
    int32_t qi; __builtin_memcpy(&qi, &s, 4);
    qi -= 0x4b400000;
    float qf = s - 0x1.8p+23f;
    float r = ((x - qf * 0x1.920000p+0f) - qf * 0x1.fb4000p-12f) - qf * 0x1.4442d2p-24f;
    float r2 = r * r;
    float sv = r + r * r2 * (-0x1.555556p-3f + r2 * (0x1.111112p-7f - r2 * 0x1.a01a02p-13f));
    float cv = 1.0f + r2 * (-0.5f + r2 * (0x1.555556p-5f + r2 * (-0x1.6c16c2p-10f + r2 * 0x1.a01a02p-16f)));
    float v = (qi & 1) ? cv : sv;
    return (qi & 2) ? -v : v;
}
static inline __device__ float cosf(float x) {
    float t = x * 0x1.45f306p-1f;
    float s = t + 0x1.8p+23f;
    int32_t qi; __builtin_memcpy(&qi, &s, 4);
    qi -= 0x4b400000;
    float qf = s - 0x1.8p+23f;
    float r = ((x - qf * 0x1.920000p+0f) - qf * 0x1.fb4000p-12f) - qf * 0x1.4442d2p-24f;
    float r2 = r * r;
    float sv = r + r * r2 * (-0x1.555556p-3f + r2 * (0x1.111112p-7f - r2 * 0x1.a01a02p-13f));
    float cv = 1.0f + r2 * (-0.5f + r2 * (0x1.555556p-5f + r2 * (-0x1.6c16c2p-10f + r2 * 0x1.a01a02p-16f)));
    float v = (qi & 1) ? -sv : cv;
    return (qi & 2) ? -v : v;
}
static inline __device__ float tanf(float x) { return sinf(x) / cosf(x); }
static inline __device__ float fmodf(float x, float y) { return x - truncf(x / y) * y; }
static inline __device__ int isnan(float x) { return __builtin_isnan(x); }
static inline __device__ int isinf(float x) { return __builtin_isinf(x); }
static inline __device__ int isfinite(float x) { return __builtin_isfinite(x); }
static inline __device__ float __expf(float x) { return expf(x); }
static inline __device__ float __logf(float x) { return logf(x); }
static inline __device__ float __log2f(float x) { return log2f(x); }
static inline __device__ float __log10f(float x) { return log10f(x); }
static inline __device__ float __sinf(float x) { return sinf(x); }
static inline __device__ float __cosf(float x) { return cosf(x); }
static inline __device__ float __tanf(float x) { return tanf(x); }
static inline __device__ float __powf(float x, float y) { return powf(x, y); }
static inline __device__ float __fdividef(float x, float y) { return x / y; }
static inline __device__ float __frcp_rn(float x) { return 1.0f / x; }
static inline __device__ float __fsqrt_rn(float x) { return sqrtf(x); }
static inline __device__ float __frsqrt_rn(float x) { return rsqrtf(x); }
template <typename T>
static inline __device__ T atomicAdd(T *p, T v) {
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}
#endif
