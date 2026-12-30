/*
 * kuda_dev.c - KUDA device plumbing for the torch subset.
 *
 * Lazy process-wide init: kuInit -> device 0 -> context -> stream -> module.
 * Module source follows the backend: the CPU sim backend loads the built-in
 * operator descriptor (kuda_sim_module_ops); a real BSP loads TORCH_KUDA_IMAGE
 * when set, otherwise tries /apps/kuda/cubin/ops.kfatbin and falls back to
 * /apps/kuda/cubin/ops.cubin.
 *
 * Read-only model weights / norm parameters can stay device-resident in an
 * LRU cache keyed by (storage, host pointer, byte length) while the host
 * storage remains canonical.  Mutations (torch_fill_, torch_copy_) and
 * storage teardown invalidate matching entries, and VRAM OOM automatically
 * evicts unpinned LRU entries before retrying allocation.  Set
 * TORCH_KUDA_CACHE=0 to disable caching.
 */
#include "torch_internal.h"
#include <kuda.h>
#include <kuda_sim.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int initialized;      /* 0 = not tried, 1 = ok, -1 = unavailable */
static CUcontext ctx;
static CUstream stream;
static CUmodule module;
static char kdev_name[128];

#define FN_CACHE 32
static struct {
    const char *name;
    CUfunction fn;
} fn_cache[FN_CACHE];
static int fn_cached;

static const char *last_launch_kernel;
static int last_launch_gridx;
static int last_launch_blockx;

/* --- LRU device-resident buffer cache ----------------------------------- */

#define CACHE_SLOTS    2048u
#define CACHE_MASK     (CACHE_SLOTS - 1u)
#define CACHE_MAX_LIVE 1024u

enum { SLOT_EMPTY = 0, SLOT_LIVE = 1, SLOT_TOMB = 2 };

struct cache_entry {
    unsigned char        state;
    const torch_storage *storage;
    const void          *host;
    size_t               bytes;
    torch_dptr           dptr;
    uint64_t             lru;
    int                  pins;
};

static struct cache_entry cache_tab[CACHE_SLOTS];
static unsigned cache_live;
static unsigned cache_tombs;
static uint64_t cache_clock;
static unsigned long long stat_hits;
static unsigned long long stat_misses;
static unsigned long long stat_evictions;

static uint32_t cache_hash(const torch_storage *s, const void *host,
                           size_t bytes)
{
    uint64_t x = (uint64_t)(uintptr_t)s * 0x9e3779b97f4a7c15ULL;
    x ^= (uint64_t)(uintptr_t)host * 0xbf58476d1ce4e5b9ULL;
    x ^= (uint64_t)bytes * 0x94d049bb133111ebULL;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    return (uint32_t)x & CACHE_MASK;
}

static int cache_enabled(void)
{
    const char *e = getenv("TORCH_KUDA_CACHE");
    return !(e && e[0] == '0' && e[1] == '\0');
}

static void cache_compact(void)
{
    struct cache_entry tmp[CACHE_MAX_LIVE];
    unsigned n = 0;
    for (unsigned i = 0; i < CACHE_SLOTS; i++) {
        if (cache_tab[i].state == SLOT_LIVE)
            tmp[n++] = cache_tab[i];
    }
    memset(cache_tab, 0, sizeof(cache_tab));
    cache_live = 0;
    cache_tombs = 0;
    for (unsigned i = 0; i < n; i++) {
        uint32_t idx = cache_hash(tmp[i].storage, tmp[i].host, tmp[i].bytes);
        while (cache_tab[idx].state == SLOT_LIVE)
            idx = (idx + 1u) & CACHE_MASK;
        cache_tab[idx] = tmp[i];
        cache_live++;
    }
}

static struct cache_entry *cache_find(const torch_storage *s, const void *host,
                                      size_t bytes)
{
    if (cache_live == 0)
        return NULL;
    uint32_t idx = cache_hash(s, host, bytes);
    for (unsigned step = 0; step < CACHE_SLOTS; step++) {
        struct cache_entry *e = &cache_tab[idx];
        if (e->state == SLOT_EMPTY)
            return NULL;
        if (e->state == SLOT_LIVE && e->storage == s &&
            e->host == host && e->bytes == bytes)
            return e;
        idx = (idx + 1u) & CACHE_MASK;
    }
    return NULL;
}

static int cache_evict_one_lru(void)
{
    if (cache_live == 0)
        return 0;
    struct cache_entry *victim = NULL;
    for (unsigned i = 0; i < CACHE_SLOTS; i++) {
        struct cache_entry *e = &cache_tab[i];
        if (e->state == SLOT_LIVE && e->pins == 0) {
            if (!victim || e->lru < victim->lru)
                victim = e;
        }
    }
    if (!victim)
        return 0;
    kuMemFree((CUdeviceptr)victim->dptr);
    victim->state = SLOT_TOMB;
    victim->storage = NULL;
    victim->host = NULL;
    victim->dptr = 0;
    cache_live--;
    cache_tombs++;
    stat_evictions++;
    return 1;
}

static struct cache_entry *cache_insert(const torch_storage *s,
                                        const void *host, size_t bytes,
                                        torch_dptr dptr)
{
    if (cache_live >= CACHE_MAX_LIVE) {
        if (!cache_evict_one_lru())
            return NULL;
    }
    if (cache_tombs > 512u)
        cache_compact();
    uint32_t idx = cache_hash(s, host, bytes);
    struct cache_entry *tomb = NULL;
    for (unsigned step = 0; step < CACHE_SLOTS; step++) {
        struct cache_entry *e = &cache_tab[idx];
        if (e->state == SLOT_EMPTY) {
            struct cache_entry *dst = tomb ? tomb : e;
            if (dst->state == SLOT_TOMB)
                cache_tombs--;
            dst->state = SLOT_LIVE;
            dst->storage = s;
            dst->host = host;
            dst->bytes = bytes;
            dst->dptr = dptr;
            dst->lru = ++cache_clock;
            dst->pins = 1;
            cache_live++;
            return dst;
        }
        if (e->state == SLOT_TOMB && !tomb)
            tomb = e;
        idx = (idx + 1u) & CACHE_MASK;
    }
    if (tomb) {
        cache_tombs--;
        tomb->state = SLOT_LIVE;
        tomb->storage = s;
        tomb->host = host;
        tomb->bytes = bytes;
        tomb->dptr = dptr;
        tomb->lru = ++cache_clock;
        tomb->pins = 1;
        cache_live++;
        return tomb;
    }
    return NULL;
}

static int fail(CUresult r, const char *what)
{
    const char *s = NULL;
    kuGetErrorString(r, &s);
    torch_set_error("kuda: %s failed: %s (%d)", what, s ? s : "?", (int)r);
    return -1;
}

static int setup(void)
{
    CUresult r = kuInit(0);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuInit");
    int ndev = 0;
    r = kuDeviceGetCount(&ndev);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuDeviceGetCount");
    if (ndev == 0) {
        torch_set_error("kuda: no device");
        return -1;
    }
    CUdevice dev;
    r = kuDeviceGet(&dev, 0);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuDeviceGet");
    r = kuDeviceGetName(kdev_name, sizeof(kdev_name), dev);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuDeviceGetName");
    r = kuCtxCreate(&ctx, 0, dev);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuCtxCreate");
    r = kuStreamCreate(&stream, KU_STREAM_DEFAULT);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuStreamCreate");
    if (strstr(kdev_name, "sim")) {
        r = kuModuleLoadData(&module, &kuda_sim_module_ops);
        if (r != KUDA_SUCCESS)
            return fail(r, "kuModuleLoadData(sim ops)");
    } else {
        const char *img = getenv("TORCH_KUDA_IMAGE");
        if (img && *img) {
            r = kuModuleLoad(&module, img);
            if (r != KUDA_SUCCESS)
                return fail(r, img);
        } else {
            static const char *const defaults[] = {
                "/apps/kuda/cubin/ops.kfatbin",
                "/apps/kuda/cubin/ops.cubin",
                /* apple/m4 stages its shared image here (libs/kuda Makefile) */
                "/lib/kuda/ops.m4",
            };
            unsigned i;
            for (i = 0; i < sizeof(defaults) / sizeof(defaults[0]); i++) {
                r = kuModuleLoad(&module, defaults[i]);
                if (r == KUDA_SUCCESS)
                    break;
            }
            if (r != KUDA_SUCCESS)
                return fail(r, defaults[i - 1]);
        }
    }
    return 0;
}

int torch_kuda_ready(void)
{
    if (initialized == 0)
        initialized = setup() == 0 ? 1 : -1;
    return initialized == 1 ? 0 : -1;
}

int torch_kuda_available(void)
{
    return torch_kuda_ready() == 0;
}

const char *torch_kuda_device_name(void)
{
    if (torch_kuda_ready() != 0)
        return "";
    return kdev_name;
}

int torch_kuda_alloc(size_t bytes, torch_dptr *out)
{
    if (torch_kuda_ready() != 0)
        return -1;
    /* Round up to a 4-byte multiple so word-addressed SSBO backends (e.g.
     * Vulkan/GLSL reading 2-byte-aligned 210B Q6_K tail scales as uint32)
     * never straddle the end of a device buffer under robustBufferAccess. */
    size_t req = bytes ? ((bytes + 3u) & ~(size_t)3u) : 4u;
    for (;;) {
        CUdeviceptr d = 0;
        CUresult r = kuMemAlloc(&d, req);
        if (r == KUDA_SUCCESS) {
            *out = (torch_dptr)d;
            return 0;
        }
        if (r != KUDA_ERROR_OUT_OF_MEMORY || !cache_evict_one_lru())
            return fail(r, "kuMemAlloc");
    }
}

int torch_kuda_upload(const void *host, size_t bytes, torch_dptr *out)
{
    if (torch_kuda_alloc(bytes, out) != 0)
        return -1;
    if (bytes) {
        CUresult r = kuMemcpyHtoD((CUdeviceptr)*out, host, bytes);
        if (r != KUDA_SUCCESS) {
            kuMemFree((CUdeviceptr)*out);
            *out = 0;
            return fail(r, "kuMemcpyHtoD");
        }
    }
    return 0;
}

int torch_kuda_upload_at(torch_dptr d, size_t off, const void *host,
                         size_t bytes)
{
    if (!d)
        return fail(KUDA_ERROR_INVALID_VALUE, "upload_at null device ptr");
    if (torch_kuda_ready() != 0)
        return -1;
    if (bytes == 0)
        return 0;
    CUresult r = kuMemcpyHtoD((CUdeviceptr)(d + off), host, bytes);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuMemcpyHtoD(at)");
    return 0;
}

int torch_kuda_cache_pin(const torch_storage *s, const void *host,
                         size_t bytes, torch_dptr *out, int *cached_out)
{
    *cached_out = 0;
    if (!s || !host || bytes == 0 || !cache_enabled())
        return torch_kuda_upload(host, bytes, out);
    struct cache_entry *e = cache_find(s, host, bytes);
    if (e) {
        e->lru = ++cache_clock;
        e->pins++;
        stat_hits++;
        *out = e->dptr;
        *cached_out = 1;
        return 0;
    }
    stat_misses++;
    torch_dptr d = 0;
    if (torch_kuda_upload(host, bytes, &d) != 0)
        return -1;
    if (cache_insert(s, host, bytes, d) != NULL)
        *cached_out = 1;
    *out = d;
    return 0;
}

void torch_kuda_cache_unpin(const torch_storage *s, const void *host,
                            size_t bytes, torch_dptr d, int cached)
{
    if (!d)
        return;
    if (!cached) {
        torch_kuda_release(d);
        return;
    }
    struct cache_entry *e = cache_find(s, host, bytes);
    if (e && e->pins > 0)
        e->pins--;
}

void torch_kuda_cache_invalidate(const torch_storage *s)
{
    if (!s || cache_live == 0)
        return;
    for (unsigned i = 0; i < CACHE_SLOTS; i++) {
        struct cache_entry *e = &cache_tab[i];
        if (e->state == SLOT_LIVE && e->storage == s) {
            kuMemFree((CUdeviceptr)e->dptr);
            e->state = SLOT_TOMB;
            e->storage = NULL;
            e->host = NULL;
            e->dptr = 0;
            e->pins = 0;
            cache_live--;
            cache_tombs++;
        }
    }
    if (cache_live == 0 && cache_tombs > 0) {
        memset(cache_tab, 0, sizeof(cache_tab));
        cache_tombs = 0;
    }
}

void torch_kuda_cache_clear(void)
{
    if (cache_live == 0) {
        if (cache_tombs > 0) {
            memset(cache_tab, 0, sizeof(cache_tab));
            cache_tombs = 0;
        }
        return;
    }
    for (unsigned i = 0; i < CACHE_SLOTS; i++) {
        struct cache_entry *e = &cache_tab[i];
        if (e->state == SLOT_LIVE && e->pins == 0) {
            kuMemFree((CUdeviceptr)e->dptr);
            e->state = SLOT_TOMB;
            e->storage = NULL;
            e->host = NULL;
            e->dptr = 0;
            cache_live--;
            cache_tombs++;
            stat_evictions++;
        }
    }
    if (cache_live == 0) {
        memset(cache_tab, 0, sizeof(cache_tab));
        cache_tombs = 0;
    }
}

void torch_kuda_cache_stats(unsigned long long *hits,
                            unsigned long long *misses,
                            unsigned long long *evictions,
                            unsigned long long *entries)
{
    if (hits) *hits = stat_hits;
    if (misses) *misses = stat_misses;
    if (evictions) *evictions = stat_evictions;
    if (entries) *entries = cache_live;
}

int torch_kuda_download(void *host, torch_dptr d, size_t bytes)
{
    if (torch_kuda_ready() != 0)
        return -1;
    CUresult r = kuMemcpyDtoH(host, (CUdeviceptr)d, bytes);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuMemcpyDtoH");
    return 0;
}

int torch_kuda_copy_dtod(torch_dptr dst, torch_dptr src, size_t bytes)
{
    if (!dst || !src)
        return fail(KUDA_ERROR_INVALID_VALUE, "copy_dtod null device ptr");
    if (torch_kuda_ready() != 0)
        return -1;
    if (bytes == 0)
        return 0;
    CUresult r = kuMemcpyDtoD((CUdeviceptr)dst, (CUdeviceptr)src, bytes);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuMemcpyDtoD");
    return 0;
}

int torch_kuda_memset(torch_dptr d, unsigned char value, size_t bytes)
{
    if (!d)
        return fail(KUDA_ERROR_INVALID_VALUE, "memset null device ptr");
    if (torch_kuda_ready() != 0)
        return -1;
    if (bytes == 0)
        return 0;
    CUresult r = kuMemsetD8((CUdeviceptr)d, value, bytes);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuMemsetD8");
    return 0;
}

void torch_kuda_release(torch_dptr d)
{
    if (d)
        kuMemFree((CUdeviceptr)d);
}

int torch_kuda_launch_async(const char *kernel, int gridx, int blockx,
                            void **params)
{
    CUfunction fn = NULL;
    for (int i = 0; i < fn_cached; i++) {
        if (strcmp(fn_cache[i].name, kernel) == 0) {
            fn = fn_cache[i].fn;
            break;
        }
    }
    if (!fn) {
        CUresult r = kuModuleGetFunction(&fn, module, kernel);
        if (r != KUDA_SUCCESS)
            return fail(r, kernel);
        if (fn_cached < FN_CACHE) {
            fn_cache[fn_cached].name = kernel;
            fn_cache[fn_cached].fn = fn;
            fn_cached++;
        }
    }
    if (gridx < 1)
        gridx = 1;
    last_launch_kernel = kernel;
    last_launch_gridx = gridx;
    last_launch_blockx = blockx;
    CUresult r = kuLaunchKernel(fn, (unsigned)gridx, 1, 1,
                                (unsigned)blockx, 1, 1, 0, stream,
                                params, NULL);
    if (r != KUDA_SUCCESS)
        return fail(r, kernel);
    return 0;
}

int torch_kuda_sync(void)
{
    CUresult r = kuStreamSynchronize(stream);
    if (r != KUDA_SUCCESS)
        return fail(r, "kuStreamSynchronize");
    return 0;
}

int torch_kuda_launch(const char *kernel, int gridx, int blockx, void **params)
{
    if (torch_kuda_launch_async(kernel, gridx, blockx, params) != 0)
        return -1;
    return torch_kuda_sync();
}

void torch_kuda_last_launch(const char **kernel, int *gridx, int *blockx)
{
    if (kernel) *kernel = last_launch_kernel;
    if (gridx) *gridx = last_launch_gridx;
    if (blockx) *blockx = last_launch_blockx;
}
