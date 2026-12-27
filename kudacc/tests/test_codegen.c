/*
 * test_codegen.c - host test for the kudacc CUDA -> GLSL code generator.
 * Parses real ops kernels (GPU branch) and emits GLSL + kmeta, checking the
 * emission succeeds and printing the shader for inspection.  No GPU toolchain
 * needed; validates the lowering model on the host.
 */
#include "../src/codegen/glsl.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static int g_fail;
static void check(int cond, const char *what)
{
    if (!cond) { printf("  FAIL: %s\n", what); g_fail++; }
    else       printf("  ok:   %s\n", what);
}

/* freestanding typedefs the stub headers will provide in the real driver */
static const char *PRE =
    "typedef unsigned long size_t;\n"
    "typedef unsigned long uintptr_t;\n"
    "typedef unsigned int uint32_t;\n"
    "typedef unsigned short uint16_t;\n"
    "typedef short int16_t;\n"
    "typedef unsigned char uint8_t;\n"
    "typedef signed char int8_t;\n";

static const char *VEC_ADD =
    "extern \"C\" {\n"
    "__global__ void vec_add(const float *a, const float *b, float *c, int n)\n"
    "{\n"
    "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    int stride = gridDim.x * blockDim.x;\n"
    "    if ((n & 3) == 0 &&\n"
    "        (((uintptr_t)a | (uintptr_t)b | (uintptr_t)c) & 15) == 0) {\n"
    "        int n4 = n >> 2;\n"
    "        const float4 *a4 = (const float4 *)a;\n"
    "        const float4 *b4 = (const float4 *)b;\n"
    "        float4 *c4 = (float4 *)c;\n"
    "        for (int j = i; j < n4; j += stride) {\n"
    "            float4 x = a4[j], y = b4[j];\n"
    "            c4[j] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);\n"
    "        }\n"
    "    } else {\n"
    "        for (int j = i; j < n; j += stride)\n"
    "            c[j] = a[j] + b[j];\n"
    "    }\n"
    "}\n"
    "}\n";

static const char *SCALE =
    "extern \"C\" {\n"
    "__global__ void scale_f32(float *x, const float *scale, int n)\n"
    "{\n"
    "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    if (i >= n)\n"
    "        return;\n"
    "    x[i] *= *scale;\n"
    "}\n"
    "}\n";

/* device-function inlining (silu.cu GPU branch) */
static const char *SILU =
    "extern \"C\" {\n"
    "__device__ __forceinline__ float silu1(float v)\n"
    "{\n"
    "    return v / (1.0f + expf(-v));\n"
    "}\n"
    "__global__ void silu(float *x, int n)\n"
    "{\n"
    "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    if (i < n)\n"
    "        x[i] = silu1(x[i]);\n"
    "}\n"
    "}\n";

/* warp shuffle in uniform flow (reduction loop) */
static const char *SHFL =
    "extern \"C\" {\n"
    "__global__ void shfl_sum(float *x, float *y, int n)\n"
    "{\n"
    "    int i = threadIdx.x;\n"
    "    float v = x[i];\n"
    "    for (int o = 16; o; o >>= 1)\n"
    "        v += __shfl_down_sync(0xffffffffu, v, o);\n"
    "    if (i == 0)\n"
    "        y[blockIdx.x] = v;\n"
    "}\n"
    "}\n";

/* device function taking a pointer into __shared__ memory */
static const char *SHDEV =
    "extern \"C\" {\n"
    "__device__ float sum_red(float *red)\n"
    "{\n"
    "    return red[0] + red[1];\n"
    "}\n"
    "__global__ void shdev(float *y)\n"
    "{\n"
    "    __shared__ float red[32];\n"
    "    red[threadIdx.x] = 1.0f;\n"
    "    __syncthreads();\n"
    "    const float *rp = red + blockIdx.x;\n"
    "    y[blockIdx.x] = sum_red(red) + rp[1];\n"
    "}\n"
    "}\n";

static const char *PTRSEL =
    "extern \"C\" {\n"
    "__global__ void ptrsel(const float *a, const float *b, float *y, int n)\n"
    "{\n"
    "    const float *p = n ? a : b;\n"
    "    const float *z = n ? a : NULL;\n"
    "    y[0] = p[0];\n"
    "    if (z) y[1] = z[0]; else y[1] = 0.0f;\n"
    "}\n"
    "}\n";

/* rmsnorm.cu GPU branch: block-per-row reduction with a warp shuffle inside
 * a warp-uniform if (wid == 0) -> exercises if-conversion end to end */
static const char *RMSNORM =
    "extern \"C\" {\n"
    "__device__ __forceinline__ float rms_block_sum(float v, float *red)\n"
    "{\n"
    "    __syncthreads();\n"
    "    for (int o = 16; o; o >>= 1)\n"
    "        v += __shfl_down_sync(0xffffffffu, v, o);\n"
    "    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;\n"
    "    if (lane == 0)\n"
    "        red[wid] = v;\n"
    "    __syncthreads();\n"
    "    int nw = (blockDim.x + 31) >> 5;\n"
    "    if (wid == 0) {\n"
    "        v = (lane < nw) ? red[lane] : 0.0f;\n"
    "        for (int o = 16; o; o >>= 1)\n"
    "            v += __shfl_down_sync(0xffffffffu, v, o);\n"
    "        if (lane == 0)\n"
    "            red[0] = v;\n"
    "    }\n"
    "    __syncthreads();\n"
    "    return red[0];\n"
    "}\n"
    "__global__ void rmsnorm(const float *x, const float *gamma, float *y,\n"
    "                        int rows, int cols, float eps)\n"
    "{\n"
    "    if (gridDim.x != rows) {\n"
    "        int row = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "        if (row >= rows)\n"
    "            return;\n"
    "        const float *xr = x + (size_t)row * cols;\n"
    "        float *yr = y + (size_t)row * cols;\n"
    "        float ss = 0.0f;\n"
    "        for (int j = 0; j < cols; j++)\n"
    "            ss += xr[j] * xr[j];\n"
    "        float inv = 1.0f / sqrtf(ss / (float)cols + eps);\n"
    "        for (int j = 0; j < cols; j++)\n"
    "            yr[j] = gamma[j] * xr[j] * inv;\n"
    "        return;\n"
    "    }\n"
    "    int row = blockIdx.x;\n"
    "    const float *xr = x + (size_t)row * cols;\n"
    "    float *yr = y + (size_t)row * cols;\n"
    "    int tid = threadIdx.x;\n"
    "    __shared__ float red[32];\n"
    "    int vec = (cols & 3) == 0 &&\n"
    "        (((uintptr_t)xr | (uintptr_t)yr | (uintptr_t)gamma) & 15) == 0;\n"
    "    float ss = 0.0f;\n"
    "    if (vec) {\n"
    "        const float4 *x4 = (const float4 *)xr;\n"
    "        for (int j = tid; j < cols >> 2; j += blockDim.x) {\n"
    "            float4 v = x4[j];\n"
    "            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;\n"
    "        }\n"
    "    } else {\n"
    "        for (int j = tid; j < cols; j += blockDim.x) {\n"
    "            float v = xr[j];\n"
    "            ss += v * v;\n"
    "        }\n"
    "    }\n"
    "    float inv = rsqrtf(rms_block_sum(ss, red) / (float)cols + eps);\n"
    "    if (vec) {\n"
    "        const float4 *x4 = (const float4 *)xr;\n"
    "        const float4 *g4 = (const float4 *)gamma;\n"
    "        float4 *y4 = (float4 *)yr;\n"
    "        for (int j = tid; j < cols >> 2; j += blockDim.x) {\n"
    "            float4 v = x4[j], g = g4[j];\n"
    "            y4[j] = make_float4(v.x * inv * g.x, v.y * inv * g.y,\n"
    "                                v.z * inv * g.z, v.w * inv * g.w);\n"
    "        }\n"
    "    } else {\n"
    "        for (int j = tid; j < cols; j += blockDim.x)\n"
    "            yr[j] = gamma[j] * xr[j] * inv;\n"
    "    }\n"
    "}\n"
    "}\n";

/* local typedef {x,y,z,w} -> vec4 shaping + multi-declarator pointer init */
static const char *GAP_VEC =
    "extern \"C\" {\n"
    "__global__ void gap_vec(const float *a, const float *b, float *c, int n)\n"
    "{\n"
    "    typedef struct { float x, y, z, w; } f4;\n"
    "    const float4 *a4 = (const float4 *)a, *b4 = (const float4 *)b;\n"
    "    f4 v = a4[threadIdx.x];\n"
    "    float4 w = b4[threadIdx.x];\n"
    "    c[threadIdx.x] = fmaf(v.x, v.w, w.y);\n"
    "}\n"
    "}\n";

/* const-expr shared size + 2D shared array + private local array */
static const char *GAP_ARR =
    "extern \"C\" {\n"
    "__global__ void gap_arr(float *y, int n)\n"
    "{\n"
    "    __shared__ float tile[8 * 16];\n"
    "    __shared__ float tab[4][32];\n"
    "    float loc[16];\n"
    "    int t = threadIdx.x;\n"
    "    tab[t >> 5][t & 31] = (float)t;\n"
    "    tile[t] = tab[0][t & 31];\n"
    "    loc[t & 15] = tile[t];\n"
    "    __syncthreads();\n"
    "    y[t] = loc[(t + 1) & 15] + tile[t];\n"
    "}\n"
    "}\n";

/* void device call with &local output aliasing + void-cast discard +
 * pointer truth tests (if (p) / p != NULL -> u_null_mask bits) */
static const char *GAP_VOID =
    "extern \"C\" {\n"
    "__device__ __forceinline__ void scale2(float *lo, float *hi, float k)\n"
    "{\n"
    "    *lo *= k;\n"
    "    *hi *= k;\n"
    "}\n"
    "__global__ void gap_void(const float *snap, float *x, int n)\n"
    "{\n"
    "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    float lo = x[i], hi = 0.0f;\n"
    "    scale2(&lo, &hi, 2.0f);\n"
    "    (void)n;\n"
    "    if (snap && i < n)\n"
    "        lo += snap[i];\n"
    "    if (snap != NULL)\n"
    "        hi += 1.0f;\n"
    "    x[i] = lo + hi;\n"
    "}\n"
    "}\n";

/* sub-word buffer loads/stores: signed int8_t/int16_t sign-extension,
 * direct signed byte/halfword params, and uint16/int16 byte-offset shift */
static const char *SUBWORD =
    "extern \"C\" {\n"
    "__global__ void subword(const uint8_t *w, const int8_t *s8,\n"
    "                        const uint16_t *u16, int16_t *h16, float *out, int n)\n"
    "{\n"
    "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    if (i >= n) return;\n"
    "    const int8_t *q = (const int8_t *)w;\n"
    "    int a = q[i] + s8[i] + (int)w[i];\n"
    "    int b = h16[i] + (int)u16[i];\n"
    "    h16[i] = (int16_t)(a + b);\n"
    "    out[i] = (float)(a + b);\n"
    "}\n"
    "}\n";

static void run(const char *name, const char *body, int dump)
{
    char src[8192], err[512];
    kfe_program *p;
    kfe_function *k;
    struct kmeta_kernel meta;
    char *glsl;

    snprintf(src, sizeof src, "%s%s", PRE, body);
    p = kfe_parse(src, err, sizeof err);
    if (!p) { printf("  FAIL: %s parse: %s\n", name, err); g_fail++; return; }
    k = kfe_program_find_kernel(p, name);
    if (!k) { printf("  FAIL: %s kernel not found\n", name); g_fail++; kfe_program_free(p); return; }
    glsl = kudacc_glsl_kernel(p, k, &meta, err, sizeof err, KMETA_GLSL_ES310);
    if (!glsl) { printf("  FAIL: %s codegen: %s\n", name, err); g_fail++; kfe_program_free(p); return; }
    printf("  ok:   %s emitted %zu bytes GLSL\n", name, strlen(glsl));
    check(meta.pointer_count > 0, "  pointer params classified");
    check(meta.local_size[0] > 0, "  local_size baked");
    if (!strcmp(name, "vec_add")) {
        check(strstr(glsl, "readonly buffer Buf0") != NULL &&
              strstr(glsl, "readonly buffer Buf1") != NULL, "  const params readonly");
        check(strstr(glsl, "readonly buffer Buf2") == NULL, "  output param writable");
    }
    if (!strcmp(name, "shfl_sum")) {
        check(meta.uses_shuffle == 1, "  shuffle flagged");
        check(strstr(glsl, "subgroupShuffleDown") != NULL,
              "  hardware subgroup shuffle emitted");
        check(meta.shared_size == 0, "  no shared scratch for hardware shuffle");
    }
    if (!strcmp(name, "shdev")) {
        check(meta.shared_size >= 128, "  shared array counted");
        check(strstr(glsl, "sh") != NULL, "  shared globals emitted");
        check(strstr(glsl, "uint s2 = (0u + uint(gl_WorkGroupID.x) * 4u);") &&
              strstr(glsl, "sh1[(s2 + uint(1) * 4u) / 4u]"),
              "  local shared pointer keeps its byte offset");
    }
    if (!strcmp(name, "words")) {
        check(strstr(glsl, "uint t0 = (uint(0u) + uint(gl_LocalInvocationID.x));") &&
              strstr(glsl, "b0[t0]"),
              "  hoisted word index is not divided twice");
    }
    if (!strcmp(name, "ptrsel")) {
        check(strstr(glsl, "(p3 ?") == NULL, "  integer word-address condition converted to bool");
        check(strstr(glsl, "uint bs4 = ((p3 != 0)) ? 1u : 0u;") &&
              strstr(glsl, "(bs4 == 0u)") && strstr(glsl, "(bs4 == 1u)"),
              "  ternary pointer selects between both SSBO bindings");
        check(strstr(glsl, "if (((p3 != 0) ? ((u_null_mask & 0x1u) == 0u) : false))") != NULL,
              "  ternary pointer nullness follows the runtime condition");
    }
    if (!strcmp(name, "rmsnorm")) {
        check(meta.uses_shuffle == 1, "  shuffle flagged");
        check(meta.grid_dim_present == 1, "  gridDim flagged");
        check(meta.shared_size >= 128, "  shared array counted");
        check(strstr(glsl, "subgroupShuffle") != NULL,
              "  hardware subgroup shuffle emitted");
    }
    if (!strcmp(name, "gap_vec")) {
        check(strstr(glsl, "vec4 s") != NULL, "  typedef struct shaped to vec4");
        check(strstr(glsl, "__intrinsic_ffma") != NULL,
              "  fmaf keeps fused-operation semantics");
    }
    if (!strcmp(name, "gap_arr")) {
        check(meta.shared_size >= (8 * 16 + 4 * 32) * 4,
              "  const-expr + 2D shared sizes counted");
        check(strstr(glsl, "* 32") != NULL, "  2D index flattened");
        check(strstr(glsl, "[16]") != NULL, "  private local array emitted");
    }
    if (!strcmp(name, "gap_void")) {
        check(meta.null_mask_present == 1, "  null mask flagged");
        check(strstr(glsl, "(u_null_mask & 0x1u) == 0u") != NULL,
              "  pointer truth -> null-mask bit");
        check(strstr(glsl, "*= s") != NULL, "  void call inlined via alias");
    }
    if (!strcmp(name, "subword")) {
        check(meta.params[1].elem_base == KMETA_ELEM_UINT8,
              "  int8_t* param uses byte SSBO");
        check(meta.params[3].elem_base == KMETA_ELEM_UINT16,
              "  int16_t* param uses halfword SSBO");
        check(strstr(glsl, "& 0xffu) << 24) >> 24)") != NULL,
              "  int8_t read sign-extended");
        check(strstr(glsl, ">> 1u) & 1u) * 16u)) & 0xffffu) << 16) >> 16)") != NULL,
              "  int16_t read uses halfword shift and sign-extension");
        check(strstr(glsl, ">> 1u) & 1u) * 16u)) & 0xffffu)") != NULL,
              "  uint16_t read uses halfword shift and outer parens");
        check(strstr(glsl, "<< (((t") != NULL &&
              strstr(glsl, ">> 1u) & 1u) * 16u)))") != NULL,
              "  int16_t write uses halfword byte-offset shift");
    }
    if (dump) {
        printf("---- %s.glsl ----\n%s---- end ----\n", name, glsl);
        printf("  meta: nparams=%u ptr=%u scalar=%u shared=%u grid_dim=%u rpg=%u\n",
               meta.nparams, meta.pointer_count, meta.scalar_count,
               meta.shared_size, meta.grid_dim_present, meta.rows_per_group);
    }
    free(glsl);
    kfe_program_free(p);
}

static void sidecar_test(void)
{
    char src[8192], err[512];
    kfe_program *p;
    uint8_t *sc;
    size_t n = 0;
    struct kmeta_header h;
    struct kmeta_kernel r0, r1;
    const char *payload;

    /* two compilable kernels + one out-of-subset kernel (switch fall-through) */
    snprintf(src, sizeof src, "%s%s%s"
        "__global__ void bad_switch(float *x)\n"
        "{\n"
        "    switch (threadIdx.x) {\n"
        "    case 0: x[0] = 1.0f;\n"
        "    case 1: x[1] = 2.0f; break;\n"
        "    }\n"
        "}\n", PRE, SCALE, SHDEV);
    p = kfe_parse(src, err, sizeof err);
    if (!p) { printf("  FAIL: sidecar parse: %s\n", err); g_fail++; return; }
    sc = kudacc_glsl_sidecar(p, &n, err, sizeof err);
    if (!sc) { printf("  FAIL: sidecar: %s\n", err); g_fail++; kfe_program_free(p); return; }
    memcpy(&h, sc, sizeof h);
    check(h.magic == KMETA_MAGIC && h.version == KMETA_VERSION, "sidecar header magic/version");
    check(h.kernel_count == 2, "sidecar skips out-of-subset kernel");
    check(h.total_bytes == n, "sidecar total_bytes");
    memcpy(&r0, sc + sizeof h, sizeof r0);
    memcpy(&r1, sc + sizeof h + sizeof r0, sizeof r1);
    check(!strcmp(r0.name, "scale_f32") && !strcmp(r1.name, "shdev"), "sidecar record names");
    payload = (const char *)sc + sizeof h + 2 * sizeof r0;
    check(r0.glsl_offset == 0 &&
          !strncmp(payload + r0.glsl_offset, "#version 310 es", 15), "sidecar glsl payload 0");
    check(r1.glsl_offset > r0.glsl_bytes &&
          !strncmp(payload + r1.glsl_offset, "#version 310 es", 15), "sidecar glsl payload 1");
    check(r0.glsl_bytes == strlen(payload + r0.glsl_offset) &&
          r1.glsl_bytes == strlen(payload + r1.glsl_offset), "sidecar glsl_bytes");
    check(r1.shared_size >= 128, "sidecar meta preserved");
    free(sc);
    kfe_program_free(p);
}

int main(int argc, char **argv)
{
    int dump = argc > 1 && !strcmp(argv[1], "-dump");
    printf("kudacc codegen test\n");
    run("vec_add", VEC_ADD, dump);
    run("scale_f32", SCALE, dump);
    run("silu", SILU, dump);
    run("shfl_sum", SHFL, dump);
    run("shdev", SHDEV, dump);
    kudacc_glsl_set_word_index(1);
    run("ptrsel", PTRSEL, dump);
    run("words", "__global__ void words(const uint8_t *p, uint32_t *out) {\n"
        "    uint32_t v = ((const uint32_t *)p)[threadIdx.x];\n"
        "    out[threadIdx.x] = v;\n}\n", dump);
    kudacc_glsl_set_word_index(0);
    run("ptrsel", PTRSEL, dump);
    run("rmsnorm", RMSNORM, dump);
    run("gap_vec", GAP_VEC, dump);
    run("gap_arr", GAP_ARR, dump);
    run("gap_void", GAP_VOID, dump);
    run("subword", SUBWORD, dump);
    kudacc_glsl_set_prmt(0);
    run("byte_perm_dp4a",
        "__global__ void byte_perm_dp4a(const uint32_t *a, const int *b, int *out) {\n"
        "    int i = threadIdx.x;\n"
        "    uint32_t p = __byte_perm(a[i], 0x807f0100u, 0xb510u);\n"
        "    int acc = __dp4a((int)p, b[i], 0);\n"
        "    acc = __dp4a(p, b[i], acc);\n"
        "    out[i] = acc + (int)__dp4a(p, a[i], 1u);\n"
        "}\n", dump);
    kudacc_glsl_set_prmt(1);
    sidecar_test();
    if (g_fail) { printf("\n%d FAILED\n", g_fail); return 1; }
    printf("\nALL CODEGEN CHECKS PASSED\n");
    return 0;
}