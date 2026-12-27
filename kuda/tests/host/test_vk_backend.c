/*
 * test_vk_backend.c - Host Vulkan 1.1 runtime backend conformance & graph tests.
 *
 * Exercises:
 *   1. Graceful fallback (--expect-sim): when KUDA_VK_DISABLE=1 or no matching
 *      Vulkan device exists, kuInit(0) falls back to kuda_backend_sim().
 *   2. All 46 KUDA M0 APIs on a real Vulkan 1.1 compute GPU using kudacc-built
 *      .kfatbin and raw .kvk modules.
 *   3. Vulkan-specific execution contracts: NULL device pointer arguments
 *      (u_null_mask + dummy SSBO), unaligned interior CUdeviceptr sub-slices
 *      (both readonly and writable), overlapping intra-buffer kuMemcpyDtoD_v2,
 *      0-pointer scalar kernel layouts, subgroup reduction + shared memory
 *      across multiple blockDim specializations, and kuStreamQuery polling.
 *   4. Full kuGraph* DAG build, pre-recorded VkCommandBuffer single-submit
 *      replay, parameter snapshot isolation, live kuGraphKernelNodeSetParams
 *      scalar & buffer retargeting, single-stream and cross-stream event
 *      fork/join capture, module-unload invalidation, and cascading teardown.
 */
#include <kuda.h>
#include "vk_kuda_image.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int pass_count;
static int fail_count;

#define CHECK(cond, ...) do { \
    if (cond) { \
        pass_count++; \
    } else { \
        fail_count++; \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
    } \
} while (0)

#define EXPECT(call, want) do { \
    CUresult got_ = (call); \
    CHECK(got_ == (want), "%s -> %d, want %d", #call, (int)got_, (int)(want)); \
} while (0)

#define OK(call) EXPECT(call, KUDA_SUCCESS)

static uint8_t *slurp_file(const char *path, size_t *out_sz)
{
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long n = ftell(fp);
    if (n <= 0) {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)n);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    if (fread(buf, 1, (size_t)n, fp) != (size_t)n) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_sz = (size_t)n;
    return buf;
}

static int check_u32_ramp(CUdeviceptr dptr, unsigned n,
                          uint32_t base, uint32_t stride)
{
    uint32_t host[64];
    if (n > 64)
        return 0;
    memset(host, 0xcd, sizeof(host));
    if (kuMemcpyDtoH_v2(host, dptr, (size_t)n * sizeof(uint32_t)) != KUDA_SUCCESS)
        return 0;
    for (unsigned i = 0; i < n; i++) {
        if (host[i] != base + stride * i)
            return 0;
    }
    return 1;
}

static size_t dyn_smem_cb(int threads)
{
    return (size_t)threads * sizeof(float);
}

static int run_fallback_check(void)
{
    OK(kuInit(0));
    int ndev = 0;
    OK(kuDeviceGetCount(&ndev));
    CHECK(ndev == 1, "fallback ndev=%d, want 1", ndev);
    CUdevice dev = -1;
    OK(kuDeviceGet(&dev, 0));
    char name[128] = {0};
    OK(kuDeviceGetName(name, (int)sizeof(name), dev));
    CHECK(strstr(name, "sim") != NULL,
          "expected CPU simulation fallback, got '%s'", name);
    CUcontext ctx = NULL;
    OK(kuCtxCreate_v2(&ctx, 0, dev));
    OK(kuCtxSynchronize());
    OK(kuCtxDestroy_v2(ctx));
    printf("vk fallback check: %d PASS, %d FAIL (device='%s')\n",
           pass_count, fail_count, name);
    return fail_count ? 1 : 0;
}

static void test_errors_and_lifecycle(CUcontext *out_ctx, size_t *out_total_mem)
{
    const char *estr = NULL, *ename = NULL;
    OK(kuGetErrorString(KUDA_SUCCESS, &estr));
    CHECK(estr && estr[0] != '\0', "empty error string");
    OK(kuGetErrorName(KUDA_ERROR_INVALID_VALUE, &ename));
    CHECK(ename && strcmp(ename, "KUDA_ERROR_INVALID_VALUE") == 0,
          "bad error name");
    EXPECT(kuGetErrorString(KUDA_SUCCESS, NULL), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuGetErrorName(KUDA_SUCCESS, NULL), KUDA_ERROR_INVALID_VALUE);

    int cnt = 0, ver = 0;
    EXPECT(kuDeviceGetCount(&cnt), KUDA_ERROR_NOT_INITIALIZED);
    EXPECT(kuInit(1), KUDA_ERROR_INVALID_VALUE);
    OK(kuInit(0));
    OK(kuInit(0));

    OK(kuDriverGetVersion(&ver));
    CHECK(ver == KUDA_VERSION, "driver version %d != %d", ver, KUDA_VERSION);
    EXPECT(kuDriverGetVersion(NULL), KUDA_ERROR_INVALID_VALUE);

    OK(kuDeviceGetCount(&cnt));
    CHECK(cnt >= 1, "expected >= 1 device, got %d", cnt);

    CUdevice dev = -1;
    EXPECT(kuDeviceGet(&dev, cnt), KUDA_ERROR_INVALID_DEVICE);
    OK(kuDeviceGet(&dev, 0));
    CHECK(dev == 0, "dev=%d", dev);

    char name[128] = {0};
    char tiny[2] = {'x', '!'};
    OK(kuDeviceGetName(name, (int)sizeof(name), dev));
    CHECK(name[0] != '\0', "empty device name");
    CHECK(strstr(name, "sim") == NULL,
          "expected real Vulkan GPU, got simulation device '%s'", name);
    OK(kuDeviceGetName(tiny, 1, dev));
    CHECK(tiny[0] == '\0' && tiny[1] == '!', "1-byte name truncation broken");
    EXPECT(kuDeviceGetName(name, 0, dev), KUDA_ERROR_INVALID_VALUE);

    printf("[test_vk_backend] GPU: %s (devices=%d)\n", name, cnt);

    size_t total = 0;
    OK(kuDeviceTotalMem_v2(&total, dev));
    CHECK(total > 0, "total mem is 0");
    EXPECT(kuDeviceTotalMem_v2(NULL, dev), KUDA_ERROR_INVALID_VALUE);
    *out_total_mem = total;

    int tpb = 0, warp = 0, smem = 0, major = -1, minor = -1;
    OK(kuDeviceGetAttribute(&tpb, KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev));
    OK(kuDeviceGetAttribute(&warp, KU_DEVICE_ATTRIBUTE_WARP_SIZE, dev));
    OK(kuDeviceGetAttribute(&smem, KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, dev));
    CHECK(tpb >= 64 && warp >= 1 && smem >= 16384,
          "unexpected attrs tpb=%d warp=%d smem=%d", tpb, warp, smem);
    EXPECT(kuDeviceGetAttribute(NULL, KU_DEVICE_ATTRIBUTE_WARP_SIZE, dev),
           KUDA_ERROR_INVALID_VALUE);
    OK(kuDeviceComputeCapability(&major, &minor, dev));
    CHECK(major >= 1 && minor >= 0, "compute capability %d.%d", major, minor);

    CUcontext ctx = NULL, cur = NULL;
    EXPECT(kuCtxCreate_v2(&ctx, KU_CTX_SCHED_AUTO, cnt), KUDA_ERROR_INVALID_DEVICE);
    OK(kuCtxCreate_v2(&ctx, KU_CTX_SCHED_AUTO, dev));
    CHECK(ctx != NULL, "ctx is NULL");
    OK(kuCtxGetCurrent(&cur));
    CHECK(cur == ctx, "current ctx mismatch");
    OK(kuCtxSetCurrent(NULL));
    EXPECT(kuCtxSynchronize(), KUDA_ERROR_INVALID_CONTEXT);
    OK(kuCtxSetCurrent(ctx));
    OK(kuCtxSynchronize());

    CUdevice cdev = -1;
    OK(kuCtxGetDevice(&cdev));
    CHECK(cdev == dev, "ctx dev mismatch");
    *out_ctx = ctx;
}

static void test_module_and_memory(const char *kfatbin_path,
                                   const char *kvk_path,
                                   size_t device_bytes,
                                   CUmodule *out_mod)
{
    CUmodule m = NULL;
    EXPECT(kuModuleLoad(&m, ""), KUDA_ERROR_FILE_NOT_FOUND);
    EXPECT(kuModuleLoad(&m, "/nonexistent/module.kfatbin"),
           KUDA_ERROR_FILE_NOT_FOUND);

    uint8_t garbage[128];
    memset(garbage, 0xAB, sizeof(garbage));
    EXPECT(kuModuleLoadData(&m, NULL), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuModuleLoadData(&m, garbage), KUDA_ERROR_INVALID_IMAGE);

    /* Load raw .kvk both from file and via size-less kuModuleLoadData. */
    size_t kvk_sz = 0;
    uint8_t *kvk_buf = slurp_file(kvk_path, &kvk_sz);
    CHECK(kvk_buf != NULL && kvk_sz > sizeof(struct vk_kuda_header),
          "failed to read %s", kvk_path);
    if (kvk_buf) {
        CUmodule m_kvk = NULL;
        OK(kuModuleLoad(&m_kvk, kvk_path));
        if (m_kvk)
            OK(kuModuleUnload(m_kvk));
        m_kvk = NULL;
        OK(kuModuleLoadData(&m_kvk, kvk_buf));
        if (m_kvk)
            OK(kuModuleUnload(m_kvk));

        /* Over-128-kernel header cap must be rejected cleanly. */
        struct vk_kuda_header bad_hdr;
        memcpy(&bad_hdr, kvk_buf, sizeof(bad_hdr));
        bad_hdr.kernel_count = 129u;
        uint8_t *bad = (uint8_t *)malloc(kvk_sz);
        if (bad) {
            memcpy(bad, kvk_buf, kvk_sz);
            memcpy(bad, &bad_hdr, sizeof(bad_hdr));
            EXPECT(kuModuleLoadData(&m_kvk, bad), KUDA_ERROR_INVALID_IMAGE);
            free(bad);
        }
        free(kvk_buf);
    }

    /* Load .kfatbin via kuModuleLoadData and keep it live for kernel tests. */
    size_t kf_sz = 0;
    uint8_t *kf_buf = slurp_file(kfatbin_path, &kf_sz);
    CHECK(kf_buf != NULL, "failed to read %s", kfatbin_path);
    OK(kuModuleLoad(&m, kfatbin_path));
    if (m)
        OK(kuModuleUnload(m));
    m = NULL;
    OK(kuModuleLoadData(&m, kf_buf));
    free(kf_buf);
    *out_mod = m;

    CUfunction fn_add = NULL, fn_again = NULL, fn_missing = NULL;
    EXPECT(kuModuleGetFunction(&fn_missing, m, "no_such_kernel"),
           KUDA_ERROR_NOT_FOUND);
    OK(kuModuleGetFunction(&fn_add, m, "vk_vec_add"));
    OK(kuModuleGetFunction(&fn_again, m, "vk_vec_add"));
    CHECK(fn_add != NULL && fn_add == fn_again, "function handle dedup broken");

    int bin_ver = 0, dyn_bytes = -1;
    OK(kuFuncGetAttribute(&bin_ver, KU_FUNC_ATTRIBUTE_BINARY_VERSION, fn_add));
    CHECK(bin_ver == 1000, "expected KFATBIN_ARCH_VK (1000), got %d", bin_ver);
    EXPECT(kuFuncSetAttribute(fn_add, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, -1),
           KUDA_ERROR_INVALID_VALUE);
    OK(kuFuncSetAttribute(fn_add, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 256));
    OK(kuFuncGetAttribute(&dyn_bytes, KU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn_add));
    CHECK(dyn_bytes == 256, "dyn smem=%d", dyn_bytes);

    /* Occupancy queries */
    int blocks = 0, blocks_f = 0, min_grid = 0, best_blk = 0;
    int min_grid_f = 0, best_blk_f = 0;
    OK(kuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn_add, 64, 0));
    OK(kuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        &blocks_f, fn_add, 64, 0, KU_OCCUPANCY_DEFAULT));
    CHECK(blocks > 0 && blocks == blocks_f, "occupancy blocks=%d/%d", blocks, blocks_f);
    OK(kuOccupancyMaxPotentialBlockSize(&min_grid, &best_blk, fn_add, dyn_smem_cb, 0, 128));
    OK(kuOccupancyMaxPotentialBlockSizeWithFlags(
        &min_grid_f, &best_blk_f, fn_add, dyn_smem_cb, 0, 128, KU_OCCUPANCY_DEFAULT));
    CHECK(min_grid > 0 && best_blk > 0 && best_blk <= 128 &&
          min_grid == min_grid_f && best_blk == best_blk_f,
          "occupancy potential grid=%d blk=%d", min_grid, best_blk);

    /* Memory alloc/free accounting, overlapping D2D memmove, D8/D32 memset */
    size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
    OK(kuMemGetInfo_v2(&free0, &tot0));
    CHECK(tot0 == device_bytes && free0 <= tot0, "mem info initial");

    CUdeviceptr b0 = 0, b1 = 0;
    const size_t nbytes = 128;
    EXPECT(kuMemAlloc_v2(&b0, 0), KUDA_ERROR_INVALID_VALUE);
    OK(kuMemAlloc_v2(&b0, nbytes));
    OK(kuMemAlloc_v2(&b1, nbytes));
    OK(kuMemGetInfo_v2(&free1, &tot1));
    CHECK(free1 == free0 - 2 * nbytes, "mem info delta");

    /* Interior pointer free & double free must fail with INVALID_VALUE */
    EXPECT(kuMemFree_v2(0), KUDA_ERROR_INVALID_VALUE);
    EXPECT(kuMemFree_v2(b0 + 16), KUDA_ERROR_INVALID_VALUE);

    uint32_t seq[32], got[32];
    for (unsigned i = 0; i < 32; i++)
        seq[i] = 100u + i;
    OK(kuMemcpyHtoD_v2(b0, seq, sizeof(seq)));
    /* Overlapping forward shift within b0: move [0..24) to [4..28) */
    OK(kuMemcpyDtoD_v2(b0 + 4 * sizeof(uint32_t), b0, 24 * sizeof(uint32_t)));
    memset(got, 0, sizeof(got));
    OK(kuMemcpyDtoH_v2(got, b0, sizeof(got)));
    bool overlap_ok = true;
    for (unsigned i = 0; i < 4; i++)
        if (got[i] != 100u + i) overlap_ok = false;
    for (unsigned i = 0; i < 24; i++)
        if (got[i + 4] != 100u + i) overlap_ok = false;
    CHECK(overlap_ok, "overlapping intra-buffer kuMemcpyDtoD_v2 corrupted data");

    /* D2D across distinct buffers + D8 (unaligned length 19) + D32 */
    OK(kuMemcpyDtoD_v2(b1, b0, sizeof(got)));
    uint8_t d8_out[32] = {0};
    OK(kuMemsetD8_v2(b1 + 3, 0x5Au, 19));
    OK(kuMemcpyDtoH_v2(d8_out, b1, sizeof(d8_out)));
    bool d8_ok = true;
    for (unsigned i = 3; i < 22; i++)
        if (d8_out[i] != 0x5Au) d8_ok = false;
    CHECK(d8_ok, "unaligned kuMemsetD8_v2 failed");

    EXPECT(kuMemsetD32_v2(b1 + 2, 0x12345678u, 4), KUDA_ERROR_INVALID_VALUE);
    OK(kuMemsetD32_v2(b1, 0x31e2abcdu, 8));
    OK(kuMemcpyDtoH_v2(got, b1, 8 * sizeof(uint32_t)));
    CHECK(got[0] == 0x31e2abcdu && got[7] == 0x31e2abcdu, "kuMemsetD32_v2 failed");

    OK(kuMemFree_v2(b1));
    EXPECT(kuMemFree_v2(b1), KUDA_ERROR_INVALID_VALUE);
    OK(kuMemFree_v2(b0));
    OK(kuMemGetInfo_v2(&free1, &tot1));
    CHECK(free1 == free0, "mem leak after kuMemFree_v2");
}

static void test_kernels_streams_events(CUmodule mod)
{
    CUfunction fn_add = NULL, fn_bias = NULL, fn_red = NULL, fn_noop = NULL;
    OK(kuModuleGetFunction(&fn_add, mod, "vk_vec_add"));
    OK(kuModuleGetFunction(&fn_bias, mod, "vk_opt_bias_scale"));
    OK(kuModuleGetFunction(&fn_red, mod, "vk_block_reduce"));
    OK(kuModuleGetFunction(&fn_noop, mod, "vk_noop_scalar"));

    /* 0-pointer scalar kernel launch */
    int tag = 42;
    void *noop_args[] = { &tag };
    OK(kuLaunchKernel(fn_noop, 1, 1, 1, 1, 1, 1, 0, NULL, noop_args, NULL));

    /* Launch via both kernelParams and EXTRA packed buffer, plus unaligned
     * interior CUdeviceptr slices (+12 bytes = 3 uint32s, guaranteed unaligned
     * to >=16B minStorageBufferOffsetAlignment) for BOTH readonly inputs and
     * writable output! */
    enum { PAD = 3, LEN = 19, TOT = PAD + LEN + PAD };
    uint32_t ha[TOT], hb[TOT], hout[TOT];
    for (unsigned i = 0; i < TOT; i++) {
        ha[i] = 10u + 3u * i;
        hb[i] = 5u + 7u * i;
        hout[i] = 0xdeadbeefu;
    }
    CUdeviceptr da = 0, db = 0, dout = 0;
    OK(kuMemAlloc_v2(&da, sizeof(ha)));
    OK(kuMemAlloc_v2(&db, sizeof(hb)));
    OK(kuMemAlloc_v2(&dout, sizeof(hout)));
    OK(kuMemcpyHtoD_v2(da, ha, sizeof(ha)));
    OK(kuMemcpyHtoD_v2(db, hb, sizeof(hb)));
    OK(kuMemcpyHtoD_v2(dout, hout, sizeof(hout)));

    CUdeviceptr sa = da + PAD * sizeof(uint32_t);
    CUdeviceptr sb = db + PAD * sizeof(uint32_t);
    CUdeviceptr sout = dout + PAD * sizeof(uint32_t);
    uint32_t n = LEN;
    void *add_args[] = { &sa, &sb, &sout, &n };
    OK(kuLaunchKernel(fn_add, (LEN + 7) / 8, 1, 1, 8, 1, 1, 0, NULL, add_args, NULL));
    memset(hout, 0, sizeof(hout));
    OK(kuMemcpyDtoH_v2(hout, dout, sizeof(hout)));

    bool slice_ok = true;
    for (unsigned i = 0; i < PAD; i++) {
        if (hout[i] != 0xdeadbeefu || hout[PAD + LEN + i] != 0xdeadbeefu)
            slice_ok = false;
    }
    for (unsigned i = 0; i < LEN; i++) {
        if (hout[PAD + i] != ha[PAD + i] + hb[PAD + i])
            slice_ok = false;
    }
    CHECK(slice_ok, "unaligned interior CUdeviceptr slice launch failed");

    /* EXTRA buffer launch path on stream + kuStreamQuery spin-wait + events */
    CUstream stream = NULL;
    CUevent ev0 = NULL, ev1 = NULL;
    OK(kuStreamCreate(&stream, KU_STREAM_NON_BLOCKING));
    OK(kuEventCreate(&ev0, KU_EVENT_DEFAULT));
    OK(kuEventCreate(&ev1, KU_EVENT_DEFAULT));

    uint8_t packed[3 * sizeof(CUdeviceptr) + sizeof(uint32_t)];
    uint32_t tot_n = TOT;
    memcpy(packed + 0 * sizeof(CUdeviceptr), &da, sizeof(da));
    memcpy(packed + 1 * sizeof(CUdeviceptr), &db, sizeof(db));
    memcpy(packed + 2 * sizeof(CUdeviceptr), &dout, sizeof(dout));
    memcpy(packed + 3 * sizeof(CUdeviceptr), &tot_n, sizeof(tot_n));
    size_t packed_sz = sizeof(packed);
    void *extra[] = {
        KU_LAUNCH_PARAM_BUFFER_POINTER, packed,
        KU_LAUNCH_PARAM_BUFFER_SIZE, &packed_sz,
        KU_LAUNCH_PARAM_END
    };
    OK(kuEventRecord(ev0, stream));
    OK(kuLaunchKernel(fn_add, (TOT + 15) / 16, 1, 1, 16, 1, 1, 0, stream, NULL, extra));
    /* Spin-poll kuStreamQuery without kuStreamSynchronize to verify forward progress */
    CUresult qr = KUDA_ERROR_NOT_READY;
    for (int tries = 0; tries < 1000000 && qr == KUDA_ERROR_NOT_READY; tries++)
        qr = kuStreamQuery(stream);
    CHECK(qr == KUDA_SUCCESS, "kuStreamQuery spin-poll failed: %d", (int)qr);
    OK(kuEventRecord(ev1, stream));
    OK(kuStreamWaitEvent(NULL, ev1, 0));
    OK(kuEventSynchronize(ev1));
    OK(kuEventQuery(ev1));
    float ms = -1.0f;
    OK(kuEventElapsedTime(&ms, ev0, ev1));
    CHECK(isfinite(ms) && ms >= 0.0f, "invalid event elapsed time: %f", (double)ms);

    /* Nullable pointer (u_null_mask) + float scalar push constant */
    float hx[16], hbias[16], hy[16];
    for (int i = 0; i < 16; i++) {
        hx[i] = (float)(i + 1);
        hbias[i] = 10.0f;
        hy[i] = 0.0f;
    }
    CUdeviceptr dx = 0, dbias = 0, dy = 0, dnull = 0;
    OK(kuMemAlloc_v2(&dx, sizeof(hx)));
    OK(kuMemAlloc_v2(&dbias, sizeof(hbias)));
    OK(kuMemAlloc_v2(&dy, sizeof(hy)));
    OK(kuMemcpyHtoD_v2(dx, hx, sizeof(hx)));
    OK(kuMemcpyHtoD_v2(dbias, hbias, sizeof(hbias)));

    int fn_n = 16;
    float scale = 2.5f;
    void *null_args[] = { &dx, &dnull, &dy, &scale, &fn_n };
    OK(kuLaunchKernel(fn_bias, 1, 1, 1, 16, 1, 1, 0, stream, null_args, NULL));
    OK(kuStreamSynchronize(stream));
    OK(kuMemcpyDtoH_v2(hy, dy, sizeof(hy)));
    bool null_ok = true;
    for (int i = 0; i < 16; i++) {
        if (fabsf(hy[i] - hx[i] * 2.5f) > 1e-5f)
            null_ok = false;
    }
    CHECK(null_ok, "NULL pointer u_null_mask launch failed");

    void *nonnull_args[] = { &dx, &dbias, &dy, &scale, &fn_n };
    OK(kuLaunchKernel(fn_bias, 1, 1, 1, 16, 1, 1, 0, stream, nonnull_args, NULL));
    OK(kuStreamSynchronize(stream));
    OK(kuMemcpyDtoH_v2(hy, dy, sizeof(hy)));
    bool bias_ok = true;
    for (int i = 0; i < 16; i++) {
        if (fabsf(hy[i] - (hx[i] + 10.0f) * 2.5f) > 1e-5f)
            bias_ok = false;
    }
    CHECK(bias_ok, "non-NULL bias launch failed");

    /* Subgroup shuffle + shared memory across 3 different blockDim.x sizes
     * (tests specialization constant pipeline cache on the same CUfunction). */
    enum { R_ROWS = 4, R_COLS = 512 };
    float *hr_in = (float *)malloc(R_ROWS * R_COLS * sizeof(float));
    float hr_out[R_ROWS] = {0};
    float hr_ref[R_ROWS] = {0};
    for (int r = 0; r < R_ROWS; r++) {
        double s = 0.0;
        for (int c = 0; c < R_COLS; c++) {
            float v = 0.25f * (float)((r + 1) * ((c % 17) - 8));
            hr_in[r * R_COLS + c] = v;
            s += (double)v;
        }
        hr_ref[r] = (float)s;
    }
    CUdeviceptr dr_in = 0, dr_out = 0;
    OK(kuMemAlloc_v2(&dr_in, R_ROWS * R_COLS * sizeof(float)));
    OK(kuMemAlloc_v2(&dr_out, sizeof(hr_out)));
    OK(kuMemcpyHtoD_v2(dr_in, hr_in, R_ROWS * R_COLS * sizeof(float)));

    const unsigned bdims[3] = { 64, 128, 256 };
    int rcols = R_COLS;
    void *red_args[] = { &dr_in, &dr_out, &rcols };
    for (int bi = 0; bi < 3; bi++) {
        OK(kuMemsetD32_v2(dr_out, 0, R_ROWS));
        OK(kuLaunchKernel(fn_red, R_ROWS, 1, 1, bdims[bi], 1, 1, 0,
                          stream, red_args, NULL));
        OK(kuStreamSynchronize(stream));
        OK(kuMemcpyDtoH_v2(hr_out, dr_out, sizeof(hr_out)));
        bool red_ok = true;
        for (int r = 0; r < R_ROWS; r++) {
            if (fabsf(hr_out[r] - hr_ref[r]) > 1e-3f)
                red_ok = false;
        }
        CHECK(red_ok, "vk_block_reduce failed at blockDim.x=%u", bdims[bi]);
    }

    free(hr_in);
    OK(kuMemFree_v2(dr_out));
    OK(kuMemFree_v2(dr_in));
    OK(kuMemFree_v2(dy));
    OK(kuMemFree_v2(dbias));
    OK(kuMemFree_v2(dx));
    OK(kuMemFree_v2(dout));
    OK(kuMemFree_v2(db));
    OK(kuMemFree_v2(da));
    OK(kuEventDestroy_v2(ev1));
    OK(kuEventDestroy_v2(ev0));
    OK(kuStreamDestroy_v2(stream));
}

static void fill_add_node(KUDA_KERNEL_NODE_PARAMS *p, CUfunction f,
                          unsigned grid, unsigned block, void *args[4])
{
    memset(p, 0, sizeof(*p));
    p->func = f;
    p->gridDimX = grid;  p->gridDimY = 1;  p->gridDimZ = 1;
    p->blockDimX = block; p->blockDimY = 1; p->blockDimZ = 1;
    p->kernelParams = args;
}

static void test_vulkan_graphs(CUmodule mod, const char *kfatbin_path)
{
    enum { GN = 16, GBLK = 8, GGRID = 2 };
    CUfunction fn_add = NULL;
    OK(kuModuleGetFunction(&fn_add, mod, "vk_vec_add"));

    CUdeviceptr a = 0, b = 0, c = 0, d = 0, t1 = 0, t2 = 0, out = 0;
    OK(kuMemAlloc_v2(&a, GN * 4));
    OK(kuMemAlloc_v2(&b, GN * 4));
    OK(kuMemAlloc_v2(&c, GN * 4));
    OK(kuMemAlloc_v2(&d, GN * 4));
    OK(kuMemAlloc_v2(&t1, GN * 4));
    OK(kuMemAlloc_v2(&t2, GN * 4));
    OK(kuMemAlloc_v2(&out, GN * 4));

    uint32_t ha[GN], hb[GN], hc[GN], hd[GN];
    for (unsigned i = 0; i < GN; i++) {
        ha[i] = 1u + i;
        hb[i] = 2u + i;
        hc[i] = 3u + i;
        hd[i] = 4u + i;
    }
    OK(kuMemcpyHtoD_v2(a, ha, sizeof(ha)));
    OK(kuMemcpyHtoD_v2(b, hb, sizeof(hb)));
    OK(kuMemcpyHtoD_v2(c, hc, sizeof(hc)));
    OK(kuMemcpyHtoD_v2(d, hd, sizeof(hd)));
    OK(kuMemsetD32_v2(t1, 0, GN));
    OK(kuMemsetD32_v2(t2, 0, GN));
    OK(kuMemsetD32_v2(out, 0, GN));

    /* 1. Explicit 4-node DAG -> pre-recorded VkCommandBuffer replay */
    CUgraph g = NULL;
    CUgraphNode n1 = NULL, ne = NULL, n2 = NULL, n3 = NULL;
    KUDA_KERNEL_NODE_PARAMS p;
    uint32_t count = GN;
    OK(kuGraphCreate(&g, 0));

    void *args1[4] = { &a, &b, &t1, &count };
    fill_add_node(&p, fn_add, GGRID, GBLK, args1);
    OK(kuGraphAddKernelNode(&n1, g, NULL, 0, &p));
    OK(kuGraphAddEmptyNode(&ne, g, &n1, 1));

    void *args2[4] = { &t1, &c, &t2, &count };
    CUgraphNode deps2[2] = { n1, ne };
    fill_add_node(&p, fn_add, GGRID, GBLK, args2);
    OK(kuGraphAddKernelNode(&n2, g, deps2, 2, &p));

    void *args3[4] = { &t2, &d, &out, &count };
    fill_add_node(&p, fn_add, GGRID, GBLK, args3);
    OK(kuGraphAddKernelNode(&n3, g, &n2, 1, &p));

    EXPECT(kuGraphAddDependencies(g, &n3, &n1, 1), KUDA_ERROR_INVALID_VALUE);

    CUgraphExec exec = NULL;
    OK(kuGraphInstantiate(&exec, g, 0));
    OK(kuGraphLaunch(exec, NULL));
    CHECK(check_u32_ramp(t1, GN, 3, 2), "graph explicit t1 wrong");
    CHECK(check_u32_ramp(t2, GN, 6, 3), "graph explicit t2 wrong");
    CHECK(check_u32_ramp(out, GN, 10, 4), "graph explicit out wrong");

    /* Fast replay of the pre-recorded command buffer after zeroing outputs */
    OK(kuMemsetD32_v2(t1, 0, GN));
    OK(kuMemsetD32_v2(t2, 0, GN));
    OK(kuMemsetD32_v2(out, 0, GN));
    OK(kuGraphLaunch(exec, NULL));
    CHECK(check_u32_ramp(out, GN, 10, 4), "graph pre-recorded replay wrong");

    /* Parameter snapshot isolation */
    CUdeviceptr caller_var = out;
    args3[2] = &caller_var;
    caller_var = t1;
    OK(kuMemsetD32_v2(out, 0, GN));
    OK(kuGraphLaunch(exec, NULL));
    CHECK(check_u32_ramp(out, GN, 10, 4), "graph snapshot leaked caller mutation");

    /* Live kuGraphKernelNodeSetParams: retarget output buffer AND scalar count */
    CUdeviceptr retarget = t1;
    uint32_t half_count = GN / 2;
    void *args3_mut[4] = { &t2, &d, &retarget, &half_count };
    fill_add_node(&p, fn_add, GGRID, GBLK, args3_mut);
    OK(kuGraphKernelNodeSetParams(n3, &p));
    OK(kuGraphLaunch(exec, NULL));
    /* First half of t1 updated to 10+4i; second half remains 3+2i from n1 */
    uint32_t ht1[GN] = {0};
    OK(kuMemcpyDtoH_v2(ht1, t1, sizeof(ht1)));
    bool setparams_ok = true;
    for (unsigned i = 0; i < GN / 2; i++)
        if (ht1[i] != 10u + 4u * i) setparams_ok = false;
    for (unsigned i = GN / 2; i < GN; i++)
        if (ht1[i] != 3u + 2u * i) setparams_ok = false;
    CHECK(setparams_ok, "kuGraphKernelNodeSetParams buffer+scalar retarget failed");

    OK(kuGraphExecDestroy(exec));
    OK(kuGraphDestroy(g));

    /* Empty graph */
    CUgraph ge = NULL;
    CUgraphExec ee = NULL;
    OK(kuGraphCreate(&ge, 0));
    OK(kuGraphInstantiate(&ee, ge, 0));
    OK(kuGraphLaunch(ee, NULL));
    OK(kuGraphExecDestroy(ee));
    OK(kuGraphDestroy(ge));

    /* 2. Cross-stream event fork/join stream capture -> real GPU replay */
    CUstream s1 = NULL, s2 = NULL;
    CUevent ev1 = NULL, ev2 = NULL;
    OK(kuStreamCreate(&s1, KU_STREAM_NON_BLOCKING));
    OK(kuStreamCreate(&s2, KU_STREAM_NON_BLOCKING));
    OK(kuEventCreate(&ev1, KU_EVENT_DISABLE_TIMING));
    OK(kuEventCreate(&ev2, KU_EVENT_DISABLE_TIMING));

    OK(kuMemsetD32_v2(t1, 0, GN));
    OK(kuMemsetD32_v2(t2, 0, GN));
    OK(kuMemsetD32_v2(out, 0, GN));
    args3[2] = &out;

    OK(kuStreamBeginCapture(s1, KU_STREAM_CAPTURE_MODE_GLOBAL));
    OK(kuLaunchKernel(fn_add, GGRID, 1, 1, GBLK, 1, 1, 0, s1, args1, NULL));
    OK(kuEventRecord(ev1, s1));
    OK(kuStreamWaitEvent(s2, ev1, 0));
    OK(kuLaunchKernel(fn_add, GGRID, 1, 1, GBLK, 1, 1, 0, s2, args2, NULL));
    OK(kuEventRecord(ev2, s2));
    OK(kuStreamWaitEvent(s1, ev2, 0));
    OK(kuLaunchKernel(fn_add, GGRID, 1, 1, GBLK, 1, 1, 0, s1, args3, NULL));

    /* Memory copies are refused while any stream in the context is capturing */
    uint32_t probe_word = 0;
    EXPECT(kuMemcpyDtoH_v2(&probe_word, out, sizeof(probe_word)),
           KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);

    CUgraph cap_g = NULL;
    OK(kuStreamEndCapture(s2, &cap_g));
    CHECK(cap_g == NULL, "premature graph return before join stream ended");
    OK(kuStreamEndCapture(s1, &cap_g));
    CHECK(cap_g != NULL, "capture returned NULL graph");

    /* Nothing should have executed during capture */
    CHECK(check_u32_ramp(out, GN, 0, 0), "stream capture executed prematurely");

    size_t nn = 0;
    OK(kuGraphGetNodes(cap_g, NULL, &nn));
    CHECK(nn == 5, "fork/join node count %zu != 5", nn);

    CUgraphExec cap_exec = NULL;
    OK(kuGraphInstantiate(&cap_exec, cap_g, 0));
    OK(kuGraphLaunch(cap_exec, s1));
    OK(kuStreamSynchronize(s1));
    CHECK(check_u32_ramp(out, GN, 10, 4), "captured fork/join graph output wrong");

    OK(kuGraphExecDestroy(cap_exec));
    OK(kuGraphDestroy(cap_g));

    /* 3. Module unload between instantiate and launch invalidates exec */
    CUmodule mod2 = NULL;
    CUfunction fn2 = NULL;
    OK(kuModuleLoad(&mod2, kfatbin_path));
    OK(kuModuleGetFunction(&fn2, mod2, "vk_vec_add"));
    CUgraph g2 = NULL;
    CUgraphNode n_mod2 = NULL;
    fill_add_node(&p, fn2, GGRID, GBLK, args1);
    OK(kuGraphCreate(&g2, 0));
    OK(kuGraphAddKernelNode(&n_mod2, g2, NULL, 0, &p));
    CUgraphExec e2 = NULL;
    OK(kuGraphInstantiate(&e2, g2, 0));
    OK(kuModuleUnload(mod2));
    EXPECT(kuGraphLaunch(e2, NULL), KUDA_ERROR_INVALID_HANDLE);
    OK(kuGraphExecDestroy(e2));
    OK(kuGraphDestroy(g2));

    OK(kuEventDestroy_v2(ev2));
    OK(kuEventDestroy_v2(ev1));
    OK(kuStreamDestroy_v2(s2));
    OK(kuStreamDestroy_v2(s1));

    OK(kuMemFree_v2(out));
    OK(kuMemFree_v2(t2));
    OK(kuMemFree_v2(t1));
    OK(kuMemFree_v2(d));
    OK(kuMemFree_v2(c));
    OK(kuMemFree_v2(b));
    OK(kuMemFree_v2(a));
}

int main(int argc, char **argv)
{
    int expect_sim = 0;
    int probe_only = 0;
    const char *kfatbin_path = NULL;
    const char *kvk_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--expect-sim") == 0) {
            expect_sim = 1;
        } else if (strcmp(argv[i], "--probe") == 0) {
            probe_only = 1;
        } else if (strcmp(argv[i], "--kfatbin") == 0 && i + 1 < argc) {
            kfatbin_path = argv[++i];
        } else if (strcmp(argv[i], "--kvk") == 0 && i + 1 < argc) {
            kvk_path = argv[++i];
        } else {
            fprintf(stderr,
                    "Usage: %s [--expect-sim | --probe | --kfatbin PATH --kvk PATH]\n",
                    argv[0]);
            return 2;
        }
    }

    if (expect_sim)
        return run_fallback_check();

    if (probe_only) {
        if (kuInit(0) != KUDA_SUCCESS)
            return 1;
        CUdevice dev = 0;
        char name[128] = {0};
        if (kuDeviceGet(&dev, 0) != KUDA_SUCCESS ||
            kuDeviceGetName(name, (int)sizeof(name), dev) != KUDA_SUCCESS)
            return 1;
        if (strstr(name, "sim") != NULL)
            return 1;
        printf("%s\n", name);
        return 0;
    }

    if (!kfatbin_path || !kvk_path) {
        fprintf(stderr, "Both --kfatbin and --kvk are required\n");
        return 2;
    }

    CUcontext ctx = NULL;
    CUmodule mod = NULL;
    size_t total_mem = 0;
    test_errors_and_lifecycle(&ctx, &total_mem);
    if (ctx && fail_count == 0) {
        test_module_and_memory(kfatbin_path, kvk_path, total_mem, &mod);
        if (mod) {
            test_kernels_streams_events(mod);
            test_vulkan_graphs(mod, kfatbin_path);
        }
        /* Cascading teardown with live graph + exec + module still attached */
        CUgraph live_g = NULL;
        CUgraphExec live_e = NULL;
        OK(kuGraphCreate(&live_g, 0));
        OK(kuGraphInstantiate(&live_e, live_g, 0));
        OK(kuCtxDestroy_v2(ctx));
        EXPECT(kuGraphLaunch(live_e, NULL), KUDA_ERROR_INVALID_CONTEXT);
    }

    printf("test_vk_backend: %d PASS, %d FAIL\n", pass_count, fail_count);
    return fail_count ? 1 : 0;
}
