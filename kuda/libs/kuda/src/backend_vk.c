/*
 * backend_vk.c - portable host Vulkan 1.1 compute backend for libkuda.
 *
 * Enabled at compile time with -DKUDA_VK; otherwise compiles to an empty
 * translation unit so freestanding EwokOS guest builds and default -DKUDA_SIM
 * wildcard builds (all C files in src/) remain unaffected.
 *
 * Design:
 *   - Uses VK_NO_PROTOTYPES against in-tree projects/vulkan/include headers
 *     and resolves the system Vulkan loader at runtime via dlopen/dlsym.
 *     Machines without a Vulkan loader or compute-capable ICD return 0 from
 *     probe(), causing kuInit() to fall back to kuda_backend_sim().
 *   - Consumes KVK1 modules (and KFATBIN_ARCH_VK=1000 containers unwrapped
 *     by module.c) using the freestanding vk_kuda_image parser.
 *   - Specializes blockDim.{x,y,z} via SPIR-V specialization constants 0..2,
 *     packs scalar and dimension push constants per KVK1 metadata, and binds
 *     a per-context 64-byte zeroed dummy SSBO for NULL device pointers.
 *   - Handles interior CUdeviceptr slices transparently: offsets aligned to
 *     max(minStorageBufferOffsetAlignment, 4) bind zero-copy in place;
 *     unaligned slices bounce through temporary aligned device buffers, using
 *     SPIR-V NonWritable decoration inspection to elide writeback on readonly
 *     inputs (e.g. 2-byte-aligned Q8_0 row slices).
 *   - Implements kuGraphInstantiate / kuGraphLaunch by pre-allocating per-node
 *     descriptor sets and pre-recording the entire topologically sorted DAG
 *     (with compute-to-compute memory barriers) into a reusable primary
 *     VkCommandBuffer replayed in a single vkQueueSubmit, transparently
 *     re-recording if kuGraphKernelNodeSetParams mutates node parameters.
 */
#ifdef KUDA_VK

#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#define VK_NO_PROTOTYPES
#if defined(__has_include)
#if !__has_include(<vulkan/vulkan.h>)
#error "Vulkan headers not found: pass -I<projects>/vulkan/include (or install system vulkan-headers)"
#endif
#endif
#include <vulkan/vulkan.h>

#include "internal.h"
#include "kfatbin.h"
#include "vk_kuda_image.h"

#include <ctype.h>
#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define KUDA_VK_MAX_DEVS        16
#define KUDA_VK_PIPE_CACHE_CAP  16
#define KUDA_VK_DESC_CHUNK_SETS 256u
#define KUDA_VK_QUERY_CAP       4096u
#define KUDA_VK_STG_CHUNK       (8u * 1024u * 1024u)
#define KUDA_VK_STG_TOTAL       (16u * 1024u * 1024u)
#define KUDA_VK_STG_MAX         (64u * 1024u * 1024u)
#define KUDA_VK_FENCE_TIMEOUT   30000000000ULL /* 30 s */

/* Copy dlsym void* into a typed Vulkan function pointer without triggering
 * ISO C pedantic object-to-function pointer cast warnings. */
#define VK_LOAD_SYM(dst, raw_ptr) do { \
    void *sym_ = (void *)(raw_ptr); \
    memcpy(&(dst), &sym_, sizeof(dst)); \
} while (0)

struct vk_global_fn {
    void                                      *lib;
    PFN_vkGetInstanceProcAddr                  GetInstanceProcAddr;
    PFN_vkEnumerateInstanceVersion             EnumerateInstanceVersion;
    PFN_vkEnumerateInstanceExtensionProperties EnumerateInstanceExtensionProperties;
    PFN_vkCreateInstance                       CreateInstance;
    PFN_vkDestroyInstance                      DestroyInstance;
    PFN_vkEnumeratePhysicalDevices             EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties          GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2         GetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures            GetPhysicalDeviceFeatures;
    PFN_vkGetPhysicalDeviceFeatures2           GetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceMemoryProperties    GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkEnumerateDeviceExtensionProperties   EnumerateDeviceExtensionProperties;
    PFN_vkCreateDevice                         CreateDevice;
    PFN_vkGetDeviceProcAddr                    GetDeviceProcAddr;
};

struct vk_dev_fn {
    PFN_vkDestroyDevice               DestroyDevice;
    PFN_vkGetDeviceQueue              GetDeviceQueue;
    PFN_vkDeviceWaitIdle              DeviceWaitIdle;
    PFN_vkQueueSubmit                 QueueSubmit;
    PFN_vkQueueWaitIdle               QueueWaitIdle;
    PFN_vkCreateCommandPool           CreateCommandPool;
    PFN_vkDestroyCommandPool          DestroyCommandPool;
    PFN_vkResetCommandPool            ResetCommandPool;
    PFN_vkAllocateCommandBuffers      AllocateCommandBuffers;
    PFN_vkFreeCommandBuffers          FreeCommandBuffers;
    PFN_vkResetCommandBuffer          ResetCommandBuffer;
    PFN_vkBeginCommandBuffer          BeginCommandBuffer;
    PFN_vkEndCommandBuffer            EndCommandBuffer;
    PFN_vkCreateFence                 CreateFence;
    PFN_vkDestroyFence                DestroyFence;
    PFN_vkResetFences                 ResetFences;
    PFN_vkGetFenceStatus              GetFenceStatus;
    PFN_vkWaitForFences               WaitForFences;
    PFN_vkCreateBuffer                CreateBuffer;
    PFN_vkDestroyBuffer               DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
    PFN_vkAllocateMemory              AllocateMemory;
    PFN_vkFreeMemory                  FreeMemory;
    PFN_vkBindBufferMemory            BindBufferMemory;
    PFN_vkMapMemory                   MapMemory;
    PFN_vkUnmapMemory                 UnmapMemory;
    PFN_vkCreateShaderModule          CreateShaderModule;
    PFN_vkDestroyShaderModule         DestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout   CreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout  DestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout        CreatePipelineLayout;
    PFN_vkDestroyPipelineLayout       DestroyPipelineLayout;
    PFN_vkCreatePipelineCache         CreatePipelineCache;
    PFN_vkDestroyPipelineCache        DestroyPipelineCache;
    PFN_vkGetPipelineCacheData        GetPipelineCacheData;
    PFN_vkCreateComputePipelines      CreateComputePipelines;
    PFN_vkDestroyPipeline             DestroyPipeline;
    PFN_vkCreateDescriptorPool        CreateDescriptorPool;
    PFN_vkDestroyDescriptorPool       DestroyDescriptorPool;
    PFN_vkResetDescriptorPool         ResetDescriptorPool;
    PFN_vkAllocateDescriptorSets      AllocateDescriptorSets;
    PFN_vkFreeDescriptorSets          FreeDescriptorSets;
    PFN_vkUpdateDescriptorSets        UpdateDescriptorSets;
    PFN_vkCreateQueryPool             CreateQueryPool;
    PFN_vkDestroyQueryPool            DestroyQueryPool;
    PFN_vkGetQueryPoolResults         GetQueryPoolResults;
    PFN_vkCmdBindPipeline             CmdBindPipeline;
    PFN_vkCmdBindDescriptorSets       CmdBindDescriptorSets;
    PFN_vkCmdPushConstants            CmdPushConstants;
    PFN_vkCmdDispatch                 CmdDispatch;
    PFN_vkCmdPipelineBarrier          CmdPipelineBarrier;
    PFN_vkCmdCopyBuffer               CmdCopyBuffer;
    PFN_vkCmdFillBuffer               CmdFillBuffer;
    PFN_vkCmdResetQueryPool           CmdResetQueryPool;
    PFN_vkCmdWriteTimestamp           CmdWriteTimestamp;
};

struct vk_phys_info {
    VkPhysicalDevice                   phys;
    uint32_t                           compute_qfam;
    uint32_t                           timestamp_valid_bits;
    VkPhysicalDeviceProperties         props;
    VkPhysicalDeviceSubgroupProperties sub_props;
    VkPhysicalDeviceMemoryProperties   mem_props;
    size_t                             total_mem;
};

struct vk_alloc {
    CUdeviceptr    va_base;
    size_t         size;      /* caller-requested logical byte length */
    size_t         vk_size;   /* word-aligned VkBuffer byte length */
    uint64_t       gen;       /* unique monotonic allocation generation */
    VkBuffer       buf;
    VkDeviceMemory mem;
    int            host_visible;
};

/* Temporary aligned bounce buffer created when an interior CUdeviceptr slice
 * is not aligned to max(minStorageBufferOffsetAlignment, 4). */
struct vk_bounce {
    struct vk_bounce *next;
    VkBuffer          src_buf;
    VkDeviceSize      src_off;
    VkDeviceSize      bytes;
    VkBuffer          tmp_buf;
    VkDeviceMemory    tmp_mem;
    int               writeback;
};

struct vk_desc_chunk {
    struct vk_desc_chunk *next;
    VkDescriptorPool      pool;
};

struct vk_pipe_entry {
    uint32_t   bx, by, bz;
    VkPipeline pipeline;
};

struct vk_func_priv {
    struct vk_kuda_kernel rec;
    const uint8_t        *spv_ptr;
    uint32_t             *spv_aligned; /* non-NULL only if spv_ptr wasn't 4B aligned */
    uint32_t              readonly_mask;
    VkShaderModule        shader;
    VkDescriptorSetLayout ds_layout;
    VkPipelineLayout      pipe_layout;
    struct vk_pipe_entry  pipes[KUDA_VK_PIPE_CACHE_CAP];
    int                   npipes;
};

struct vk_mod_priv {
    uint32_t             nfuncs;
    struct vk_func_priv *funcs;
};

struct vk_stream_priv {
    VkCommandPool         cmd_pool;
    VkCommandBuffer       cmd_buf;
    VkFence               fence;
    struct vk_desc_chunk *desc_chunks;
    struct vk_desc_chunk *cur_chunk;
    struct vk_bounce     *bounces;
    int                   recording;
    int                   submitted;
    uint32_t              pending_ops;
};

struct vk_event_priv {
    int            recorded;
    int            has_gpu_ts;
    uint32_t       ts_slot;
    uint64_t       host_ns;
    CUstream       stream;
};

struct vk_graph_node_snap {
    CUfunction      func;
    unsigned        grid[3];
    unsigned        block[3];
    unsigned        smem;
    uint16_t        params_size;
    uint8_t        *params_copy;
    uint64_t        bound_gen[VK_KUDA_MAX_SSBO];
    VkDescriptorSet dset;
};

struct vk_graph_exec_priv {
    size_t                     nnodes;
    struct vk_graph_node_snap *nodes;
    VkCommandPool              cmd_pool;
    VkCommandBuffer            cmd_buf;
    VkDescriptorPool           desc_pool;
    uint32_t                   desc_cap;
    VkFence                    fence;
    struct vk_bounce          *bounces;
    int                        recorded;
};

struct vk_ctx {
    const struct vk_phys_info *info;
    VkDevice                   dev;
    VkQueue                    queue;
    struct vk_dev_fn           fn;
    VkCommandPool              cmd_pool;
    VkCommandBuffer            imm_cb;
    VkFence                    imm_fence;
    VkCommandBuffer            pipe_cb[2];
    VkFence                    pipe_fence[2];
    VkDescriptorPool           imm_desc_pool;
    VkPipelineCache            pipe_cache;
    char                       pipe_cache_path[512];
    int                        pipe_cache_dirty;
    VkQueryPool                ts_pool;
    uint32_t                   ts_next;
    VkBuffer                   dummy_buf;
    VkDeviceMemory             dummy_mem;
    VkBuffer                   stg_up_buf;
    VkDeviceMemory             stg_up_mem;
    void                      *stg_up_ptr;
    size_t                     stg_up_size;
    VkBuffer                   stg_dn_buf;
    VkDeviceMemory             stg_dn_mem;
    void                      *stg_dn_ptr;
    size_t                     stg_dn_size;
    struct vk_alloc           *allocs;
    size_t                     nallocs;
    size_t                     cap_allocs;
    size_t                     used_bytes;
    uint64_t                   next_va;
    uint64_t                   next_gen;
};

static struct vk_global_fn g_vk;
static VkInstance          g_inst;
static struct vk_phys_info g_devs[KUDA_VK_MAX_DEVS];
static int                 g_ndev;
static int                 g_probed;

static uint64_t monotonic_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return 0;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int stristr_contains(const char *hay, const char *needle)
{
    size_t nl = strlen(needle);
    if (nl == 0)
        return 1;
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nl && p[i] &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i]))
            i++;
        if (i == nl)
            return 1;
    }
    return 0;
}

static unsigned align_up_u(unsigned v, unsigned a)
{
    return (v + a - 1u) & ~(a - 1u);
}

static int clamp_u32_to_int(uint32_t v, int hi)
{
    if (v == 0)
        return 1;
    return v > (uint32_t)hi ? hi : (int)v;
}

static int dev_type_rank(VkPhysicalDeviceType t)
{
    switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return 0;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 1;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:            return 3;
    default:                                     return 4;
    }
}

/* ---- Dynamic Vulkan loader & physical device probe ---------------------- */

static int vk_open_loader(void)
{
    if (g_vk.lib)
        return 0;

    const char *env_lib = getenv("KUDA_VK_LIB");
    if (env_lib && env_lib[0]) {
        g_vk.lib = dlopen(env_lib, RTLD_NOW | RTLD_LOCAL);
        if (!g_vk.lib)
            return -1;
    } else {
        static const char *const candidates[] = {
#if defined(__APPLE__)
            "libvulkan.1.dylib",
            "/usr/local/lib/libvulkan.1.dylib",
            "/opt/homebrew/lib/libvulkan.1.dylib",
            "libvulkan.dylib",
            "libMoltenVK.dylib",
            "/usr/local/lib/libMoltenVK.dylib",
            "/opt/homebrew/lib/libMoltenVK.dylib",
#else
            "libvulkan.so.1",
            "libvulkan.so",
#endif
        };
        for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
            g_vk.lib = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
            if (g_vk.lib)
                break;
        }
        if (!g_vk.lib)
            return -1;
    }

    VK_LOAD_SYM(g_vk.GetInstanceProcAddr,
                dlsym(g_vk.lib, "vkGetInstanceProcAddr"));
    if (!g_vk.GetInstanceProcAddr) {
        dlclose(g_vk.lib);
        g_vk.lib = NULL;
        return -1;
    }

    VK_LOAD_SYM(g_vk.EnumerateInstanceVersion,
                g_vk.GetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    VK_LOAD_SYM(g_vk.EnumerateInstanceExtensionProperties,
                g_vk.GetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties"));
    VK_LOAD_SYM(g_vk.CreateInstance,
                g_vk.GetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!g_vk.EnumerateInstanceExtensionProperties || !g_vk.CreateInstance)
        return -1;
    return 0;
}

static int vk_load_instance_fns(VkInstance inst)
{
#define LOAD_INST(name) do { \
    VK_LOAD_SYM(g_vk.name, g_vk.GetInstanceProcAddr(inst, "vk" #name)); \
    if (!g_vk.name) return -1; \
} while (0)
    LOAD_INST(DestroyInstance);
    LOAD_INST(EnumeratePhysicalDevices);
    LOAD_INST(GetPhysicalDeviceProperties);
    LOAD_INST(GetPhysicalDeviceProperties2);
    LOAD_INST(GetPhysicalDeviceFeatures);
    LOAD_INST(GetPhysicalDeviceFeatures2);
    LOAD_INST(GetPhysicalDeviceMemoryProperties);
    LOAD_INST(GetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(EnumerateDeviceExtensionProperties);
    LOAD_INST(CreateDevice);
    LOAD_INST(GetDeviceProcAddr);
#undef LOAD_INST
    return 0;
}

static int vk_load_device_fns(VkDevice dev, struct vk_dev_fn *fn, int want_queries)
{
#define LOAD_DEV(name) do { \
    VK_LOAD_SYM(fn->name, g_vk.GetDeviceProcAddr(dev, "vk" #name)); \
    if (!fn->name) return -1; \
} while (0)
    LOAD_DEV(DestroyDevice);
    LOAD_DEV(GetDeviceQueue);
    LOAD_DEV(DeviceWaitIdle);
    LOAD_DEV(QueueSubmit);
    LOAD_DEV(QueueWaitIdle);
    LOAD_DEV(CreateCommandPool);
    LOAD_DEV(DestroyCommandPool);
    LOAD_DEV(ResetCommandPool);
    LOAD_DEV(AllocateCommandBuffers);
    LOAD_DEV(FreeCommandBuffers);
    LOAD_DEV(ResetCommandBuffer);
    LOAD_DEV(BeginCommandBuffer);
    LOAD_DEV(EndCommandBuffer);
    LOAD_DEV(CreateFence);
    LOAD_DEV(DestroyFence);
    LOAD_DEV(ResetFences);
    LOAD_DEV(GetFenceStatus);
    LOAD_DEV(WaitForFences);
    LOAD_DEV(CreateBuffer);
    LOAD_DEV(DestroyBuffer);
    LOAD_DEV(GetBufferMemoryRequirements);
    LOAD_DEV(AllocateMemory);
    LOAD_DEV(FreeMemory);
    LOAD_DEV(BindBufferMemory);
    LOAD_DEV(MapMemory);
    LOAD_DEV(UnmapMemory);
    LOAD_DEV(CreateShaderModule);
    LOAD_DEV(DestroyShaderModule);
    LOAD_DEV(CreateDescriptorSetLayout);
    LOAD_DEV(DestroyDescriptorSetLayout);
    LOAD_DEV(CreatePipelineLayout);
    LOAD_DEV(DestroyPipelineLayout);
    LOAD_DEV(CreatePipelineCache);
    LOAD_DEV(DestroyPipelineCache);
    LOAD_DEV(GetPipelineCacheData);
    LOAD_DEV(CreateComputePipelines);
    LOAD_DEV(DestroyPipeline);
    LOAD_DEV(CreateDescriptorPool);
    LOAD_DEV(DestroyDescriptorPool);
    LOAD_DEV(ResetDescriptorPool);
    LOAD_DEV(AllocateDescriptorSets);
    LOAD_DEV(FreeDescriptorSets);
    LOAD_DEV(UpdateDescriptorSets);
    LOAD_DEV(CmdBindPipeline);
    LOAD_DEV(CmdBindDescriptorSets);
    LOAD_DEV(CmdPushConstants);
    LOAD_DEV(CmdDispatch);
    LOAD_DEV(CmdPipelineBarrier);
    LOAD_DEV(CmdCopyBuffer);
    LOAD_DEV(CmdFillBuffer);
#undef LOAD_DEV
    if (want_queries) {
        VK_LOAD_SYM(fn->CreateQueryPool,   g_vk.GetDeviceProcAddr(dev, "vkCreateQueryPool"));
        VK_LOAD_SYM(fn->DestroyQueryPool,  g_vk.GetDeviceProcAddr(dev, "vkDestroyQueryPool"));
        VK_LOAD_SYM(fn->GetQueryPoolResults, g_vk.GetDeviceProcAddr(dev, "vkGetQueryPoolResults"));
        VK_LOAD_SYM(fn->CmdResetQueryPool, g_vk.GetDeviceProcAddr(dev, "vkCmdResetQueryPool"));
        VK_LOAD_SYM(fn->CmdWriteTimestamp, g_vk.GetDeviceProcAddr(dev, "vkCmdWriteTimestamp"));
    }
    return 0;
}

static size_t compute_device_vram(const VkPhysicalDeviceMemoryProperties *mp)
{
    uint64_t vram = 0;
    for (uint32_t i = 0; i < mp->memoryHeapCount; i++) {
        if (mp->memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            vram += mp->memoryHeaps[i].size;
    }
    if (vram == 0) {
        for (uint32_t i = 0; i < mp->memoryHeapCount; i++) {
            if (mp->memoryHeaps[i].size > vram)
                vram = mp->memoryHeaps[i].size;
        }
    }
    return vram > (uint64_t)SIZE_MAX ? SIZE_MAX : (size_t)vram;
}

static int vk_probe(void)
{
    if (g_probed)
        return g_ndev;
    g_probed = 1;

    const char *dis = getenv("KUDA_VK_DISABLE");
    if (dis && dis[0] && strcmp(dis, "0") != 0)
        return 0;

    if (vk_open_loader() != 0)
        return 0;

    uint32_t loader_ver = VK_API_VERSION_1_0;
    if (g_vk.EnumerateInstanceVersion) {
        if (g_vk.EnumerateInstanceVersion(&loader_ver) != VK_SUCCESS)
            loader_ver = VK_API_VERSION_1_0;
    }
    if (loader_ver < VK_API_VERSION_1_1)
        return 0;

    uint32_t ext_n = 0;
    int has_portability_enum = 0;
    if (g_vk.EnumerateInstanceExtensionProperties(NULL, &ext_n, NULL) == VK_SUCCESS &&
        ext_n > 0) {
        VkExtensionProperties *exts =
            (VkExtensionProperties *)calloc(ext_n, sizeof(*exts));
        if (exts) {
            if (g_vk.EnumerateInstanceExtensionProperties(NULL, &ext_n, exts) == VK_SUCCESS) {
                for (uint32_t i = 0; i < ext_n; i++) {
                    if (strcmp(exts[i].extensionName,
                               "VK_KHR_portability_enumeration") == 0)
                        has_portability_enum = 1;
                }
            }
            free(exts);
        }
    }

    uint32_t req_ver = VK_API_VERSION_1_1;
#ifdef VK_API_VERSION_1_3
    if (loader_ver >= VK_API_VERSION_1_3)
        req_ver = VK_API_VERSION_1_3;
    else
#endif
    if (loader_ver >= VK_API_VERSION_1_2)
        req_ver = VK_API_VERSION_1_2;

    VkApplicationInfo app;
    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "libkuda-vk";
    app.apiVersion = req_ver;

    const char *inst_exts[1] = { "VK_KHR_portability_enumeration" };
    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (has_portability_enum) {
        ici.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        ici.enabledExtensionCount = 1;
        ici.ppEnabledExtensionNames = inst_exts;
    }

    if (g_vk.CreateInstance(&ici, NULL, &g_inst) != VK_SUCCESS)
        return 0;
    if (vk_load_instance_fns(g_inst) != 0) {
        if (g_vk.DestroyInstance)
            g_vk.DestroyInstance(g_inst, NULL);
        g_inst = VK_NULL_HANDLE;
        return 0;
    }

    uint32_t raw_n = 0;
    if (g_vk.EnumeratePhysicalDevices(g_inst, &raw_n, NULL) != VK_SUCCESS || raw_n == 0)
        return 0;
    VkPhysicalDevice *raw = (VkPhysicalDevice *)calloc(raw_n, sizeof(*raw));
    if (!raw)
        return 0;
    if (g_vk.EnumeratePhysicalDevices(g_inst, &raw_n, raw) != VK_SUCCESS) {
        free(raw);
        return 0;
    }

    int count = 0;
    for (uint32_t i = 0; i < raw_n && count < KUDA_VK_MAX_DEVS; i++) {
        VkPhysicalDeviceProperties p0;
        memset(&p0, 0, sizeof(p0));
        g_vk.GetPhysicalDeviceProperties(raw[i], &p0);
        if (p0.apiVersion < VK_API_VERSION_1_1)
            continue;

        uint32_t qn = 0;
        g_vk.GetPhysicalDeviceQueueFamilyProperties(raw[i], &qn, NULL);
        if (qn == 0)
            continue;
        VkQueueFamilyProperties *qprops =
            (VkQueueFamilyProperties *)calloc(qn, sizeof(*qprops));
        if (!qprops)
            continue;
        g_vk.GetPhysicalDeviceQueueFamilyProperties(raw[i], &qn, qprops);
        int qfam = -1;
        uint32_t ts_bits = 0;
        for (uint32_t q = 0; q < qn; q++) {
            if (qprops[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qfam = (int)q;
                ts_bits = qprops[q].timestampValidBits;
                break;
            }
        }
        free(qprops);
        if (qfam < 0)
            continue;

        struct vk_phys_info info;
        memset(&info, 0, sizeof(info));
        info.phys = raw[i];
        info.compute_qfam = (uint32_t)qfam;
        info.timestamp_valid_bits = ts_bits;
        info.sub_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

        VkPhysicalDeviceProperties2 p2;
        memset(&p2, 0, sizeof(p2));
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &info.sub_props;
        g_vk.GetPhysicalDeviceProperties2(raw[i], &p2);
        info.props = p2.properties;
        g_vk.GetPhysicalDeviceMemoryProperties(raw[i], &info.mem_props);
        info.total_mem = compute_device_vram(&info.mem_props);
        if (info.total_mem == 0)
            continue;

        g_devs[count++] = info;
    }
    free(raw);

    /* Order discrete GPUs ahead of integrated/virtual/software devices. */
    for (int i = 1; i < count; i++) {
        struct vk_phys_info cur = g_devs[i];
        int r_cur = dev_type_rank(cur.props.deviceType);
        int j = i - 1;
        while (j >= 0 && dev_type_rank(g_devs[j].props.deviceType) > r_cur) {
            g_devs[j + 1] = g_devs[j];
            j--;
        }
        g_devs[j + 1] = cur;
    }

    const char *want = getenv("KUDA_VK_DEVICE");
    if (want && want[0]) {
        int chosen = -1;
        char *end = NULL;
        long idx = strtol(want, &end, 10);
        if (end && *end == '\0' && idx >= 0 && idx < count) {
            chosen = (int)idx;
        } else {
            for (int i = 0; i < count; i++) {
                char pci_id[32];
                snprintf(pci_id, sizeof(pci_id), "%04x:%04x",
                         g_devs[i].props.vendorID, g_devs[i].props.deviceID);
                if (stristr_contains(g_devs[i].props.deviceName, want) ||
                    stristr_contains(pci_id, want)) {
                    chosen = i;
                    break;
                }
            }
        }
        if (chosen < 0)
            return 0;
        g_devs[0] = g_devs[chosen];
        count = 1;
    }

    g_ndev = count;
    return g_ndev;
}

/* ---- Device queries ----------------------------------------------------- */

static CUresult vk_device_name(CUdevice dev, char *name, int len)
{
    if (dev < 0 || dev >= g_ndev || !name || len <= 0)
        return KUDA_ERROR_INVALID_VALUE;
    snprintf(name, (size_t)len, "%s", g_devs[dev].props.deviceName);
    return KUDA_SUCCESS;
}

static CUresult vk_device_total_mem(CUdevice dev, size_t *bytes)
{
    if (dev < 0 || dev >= g_ndev || !bytes)
        return KUDA_ERROR_INVALID_VALUE;
    *bytes = g_devs[dev].total_mem;
    return KUDA_SUCCESS;
}

static CUresult vk_device_attr(CUdevice dev, CUdevice_attribute attrib, int *pi)
{
    if (dev < 0 || dev >= g_ndev || !pi)
        return KUDA_ERROR_INVALID_VALUE;
    const struct vk_phys_info *d = &g_devs[dev];
    const VkPhysicalDeviceLimits *lim = &d->props.limits;
    int max_tpb = clamp_u32_to_int(lim->maxComputeWorkGroupInvocations, 1024);
    int smem_blk = clamp_u32_to_int(lim->maxComputeSharedMemorySize, INT_MAX / 2);
    int warp = d->sub_props.subgroupSize > 0 ? (int)d->sub_props.subgroupSize : 32;

    switch (attrib) {
    case KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
        *pi = max_tpb;
        break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:
        *pi = clamp_u32_to_int(lim->maxComputeWorkGroupSize[0], INT_MAX);
        break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:
        *pi = clamp_u32_to_int(lim->maxComputeWorkGroupSize[1], INT_MAX);
        break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z:
        *pi = clamp_u32_to_int(lim->maxComputeWorkGroupSize[2], INT_MAX);
        break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:
        *pi = clamp_u32_to_int(lim->maxComputeWorkGroupCount[0], INT_MAX);
        break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:
        *pi = clamp_u32_to_int(lim->maxComputeWorkGroupCount[1], INT_MAX);
        break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z:
        *pi = clamp_u32_to_int(lim->maxComputeWorkGroupCount[2], INT_MAX);
        break;
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK:
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN:
        *pi = smem_blk;
        break;
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR:
        *pi = smem_blk * 2;
        break;
    case KU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK:
        *pi = 0;
        break;
    case KU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY:
        *pi = 64 * 1024;
        break;
    case KU_DEVICE_ATTRIBUTE_WARP_SIZE:
        *pi = warp;
        break;
    case KU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK:
    case KU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR:
        *pi = 65536;
        break;
    case KU_DEVICE_ATTRIBUTE_CLOCK_RATE:
    case KU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE:
        *pi = 1000000;
        break;
    case KU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:
        *pi = 16;
        break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR:
        *pi = 16;
        break;
    case KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR:
        *pi = max_tpb * 2;
        break;
    case KU_DEVICE_ATTRIBUTE_INTEGRATED:
        *pi = (d->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 1 : 0;
        break;
    case KU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY:
        *pi = 1;
        break;
    case KU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS:
        *pi = 1;
        break;
    case KU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH:
        *pi = 128;
        break;
    case KU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE:
        *pi = 0;
        break;
    case KU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT:
        *pi = 1;
        break;
    case KU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING:
        *pi = 0;
        break;
    case KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:
        *pi = (int)VK_API_VERSION_MAJOR(d->props.apiVersion);
        break;
    case KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:
        *pi = (int)VK_API_VERSION_MINOR(d->props.apiVersion);
        break;
    case KU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH:
        *pi = 0;
        break;
    default:
        return KUDA_ERROR_INVALID_VALUE;
    }
    return KUDA_SUCCESS;
}

/* ---- Buffer & staging helpers ------------------------------------------- */

static int find_mem_type(const VkPhysicalDeviceMemoryProperties *mp,
                         uint32_t type_bits,
                         VkMemoryPropertyFlags req,
                         VkMemoryPropertyFlags forbid)
{
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
        if ((type_bits & (1u << i)) && (f & req) == req && (f & forbid) == 0)
            return (int)i;
    }
    return -1;
}

static int create_buffer_ex(struct vk_ctx *vc, size_t size,
                            VkBufferUsageFlags usage,
                            VkMemoryPropertyFlags req,
                            VkMemoryPropertyFlags forbid,
                            VkBuffer *out_buf, VkDeviceMemory *out_mem)
{
    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size ? size : 64;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vc->fn.CreateBuffer(vc->dev, &bci, NULL, out_buf) != VK_SUCCESS)
        return -1;

    VkMemoryRequirements mr;
    memset(&mr, 0, sizeof(mr));
    vc->fn.GetBufferMemoryRequirements(vc->dev, *out_buf, &mr);
    int mt = find_mem_type(&vc->info->mem_props, mr.memoryTypeBits, req, forbid);
    if (mt < 0) {
        vc->fn.DestroyBuffer(vc->dev, *out_buf, NULL);
        *out_buf = VK_NULL_HANDLE;
        return -1;
    }

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = (uint32_t)mt;
    if (vc->fn.AllocateMemory(vc->dev, &mai, NULL, out_mem) != VK_SUCCESS) {
        vc->fn.DestroyBuffer(vc->dev, *out_buf, NULL);
        *out_buf = VK_NULL_HANDLE;
        return -1;
    }
    if (vc->fn.BindBufferMemory(vc->dev, *out_buf, *out_mem, 0) != VK_SUCCESS) {
        vc->fn.FreeMemory(vc->dev, *out_mem, NULL);
        vc->fn.DestroyBuffer(vc->dev, *out_buf, NULL);
        *out_buf = VK_NULL_HANDLE;
        *out_mem = VK_NULL_HANDLE;
        return -1;
    }
    return 0;
}

static int create_device_buffer(struct vk_ctx *vc, size_t size,
                                VkBufferUsageFlags usage,
                                VkBuffer *out_buf, VkDeviceMemory *out_mem,
                                int *out_host_vis)
{
    if (create_buffer_ex(vc, size, usage,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                         out_buf, out_mem) == 0) {
        if (out_host_vis)
            *out_host_vis = 0;
        return 0;
    }
    if (create_buffer_ex(vc, size, usage,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         0, out_buf, out_mem) == 0) {
        if (out_host_vis)
            *out_host_vis = 1;
        return 0;
    }
    if (create_buffer_ex(vc, size, usage,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                         0, out_buf, out_mem) == 0) {
        if (out_host_vis)
            *out_host_vis = 0;
        return 0;
    }
    if (create_buffer_ex(vc, size, usage,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         0, out_buf, out_mem) == 0) {
        if (out_host_vis)
            *out_host_vis = 1;
        return 0;
    }
    return -1;
}

static void free_bounce_list(struct vk_ctx *vc, struct vk_bounce **head)
{
    while (*head) {
        struct vk_bounce *b = *head;
        *head = b->next;
        if (b->tmp_buf)
            vc->fn.DestroyBuffer(vc->dev, b->tmp_buf, NULL);
        if (b->tmp_mem)
            vc->fn.FreeMemory(vc->dev, b->tmp_mem, NULL);
        free(b);
    }
}

/* ---- Context lifecycle -------------------------------------------------- */

static void vk_destroy_ctx_resources(struct vk_ctx *vc)
{
    if (!vc)
        return;
    if (vc->dev) {
        vc->fn.DeviceWaitIdle(vc->dev);
        for (size_t i = 0; i < vc->nallocs; i++) {
            if (vc->allocs[i].buf)
                vc->fn.DestroyBuffer(vc->dev, vc->allocs[i].buf, NULL);
            if (vc->allocs[i].mem)
                vc->fn.FreeMemory(vc->dev, vc->allocs[i].mem, NULL);
        }
        if (vc->pipe_cache) {
            if (vc->pipe_cache_dirty && vc->pipe_cache_path[0] &&
                vc->fn.GetPipelineCacheData) {
                size_t sz = 0;
                if (vc->fn.GetPipelineCacheData(vc->dev, vc->pipe_cache, &sz, NULL) == VK_SUCCESS &&
                    sz > 0 && sz <= (16u << 20)) {
                    uint8_t *blob = (uint8_t *)malloc(sz);
                    if (blob &&
                        vc->fn.GetPipelineCacheData(vc->dev, vc->pipe_cache, &sz, blob) == VK_SUCCESS) {
                        char tmp[544];
                        snprintf(tmp, sizeof(tmp), "%s.tmp", vc->pipe_cache_path);
                        FILE *fp = fopen(tmp, "wb");
                        if (fp) {
                            if (fwrite(blob, 1, sz, fp) == sz) {
                                fclose(fp);
                                rename(tmp, vc->pipe_cache_path);
                            } else {
                                fclose(fp);
                                remove(tmp);
                            }
                        }
                    }
                    free(blob);
                }
            }
            vc->fn.DestroyPipelineCache(vc->dev, vc->pipe_cache, NULL);
        }
        if (vc->stg_up_ptr)
            vc->fn.UnmapMemory(vc->dev, vc->stg_up_mem);
        if (vc->stg_up_buf)
            vc->fn.DestroyBuffer(vc->dev, vc->stg_up_buf, NULL);
        if (vc->stg_up_mem)
            vc->fn.FreeMemory(vc->dev, vc->stg_up_mem, NULL);
        if (vc->stg_dn_ptr)
            vc->fn.UnmapMemory(vc->dev, vc->stg_dn_mem);
        if (vc->stg_dn_buf)
            vc->fn.DestroyBuffer(vc->dev, vc->stg_dn_buf, NULL);
        if (vc->stg_dn_mem)
            vc->fn.FreeMemory(vc->dev, vc->stg_dn_mem, NULL);
        if (vc->dummy_buf)
            vc->fn.DestroyBuffer(vc->dev, vc->dummy_buf, NULL);
        if (vc->dummy_mem)
            vc->fn.FreeMemory(vc->dev, vc->dummy_mem, NULL);
        if (vc->ts_pool && vc->fn.DestroyQueryPool)
            vc->fn.DestroyQueryPool(vc->dev, vc->ts_pool, NULL);
        if (vc->imm_desc_pool)
            vc->fn.DestroyDescriptorPool(vc->dev, vc->imm_desc_pool, NULL);
        if (vc->imm_fence)
            vc->fn.DestroyFence(vc->dev, vc->imm_fence, NULL);
        for (int i = 0; i < 2; i++) {
            if (vc->pipe_fence[i])
                vc->fn.DestroyFence(vc->dev, vc->pipe_fence[i], NULL);
        }
        if (vc->cmd_pool)
            vc->fn.DestroyCommandPool(vc->dev, vc->cmd_pool, NULL);
        vc->fn.DestroyDevice(vc->dev, NULL);
    }
    free(vc->allocs);
    free(vc);
}

static CUresult vk_ctx_create(CUcontext ctx)
{
    if (ctx->dev < 0 || ctx->dev >= g_ndev)
        return KUDA_ERROR_INVALID_DEVICE;
    const struct vk_phys_info *info = &g_devs[ctx->dev];

    struct vk_ctx *vc = (struct vk_ctx *)calloc(1, sizeof(*vc));
    if (!vc)
        return KUDA_ERROR_OUT_OF_MEMORY;
    vc->info = info;
    vc->next_va = 0x10000000ULL;
    vc->next_gen = 1ULL;

    uint32_t dext_n = 0;
    int has_portability_subset = 0;
    if (g_vk.EnumerateDeviceExtensionProperties(info->phys, NULL, &dext_n, NULL) == VK_SUCCESS &&
        dext_n > 0) {
        VkExtensionProperties *dexts =
            (VkExtensionProperties *)calloc(dext_n, sizeof(*dexts));
        if (dexts) {
            if (g_vk.EnumerateDeviceExtensionProperties(info->phys, NULL, &dext_n, dexts) == VK_SUCCESS) {
                for (uint32_t i = 0; i < dext_n; i++) {
                    if (strcmp(dexts[i].extensionName, "VK_KHR_portability_subset") == 0)
                        has_portability_subset = 1;
                }
            }
            free(dexts);
        }
    }

    VkPhysicalDeviceFeatures f10_sup, f10_en;
    memset(&f10_sup, 0, sizeof(f10_sup));
    memset(&f10_en, 0, sizeof(f10_en));
    g_vk.GetPhysicalDeviceFeatures(info->phys, &f10_sup);
    f10_en.shaderInt64   = f10_sup.shaderInt64;
    f10_en.shaderFloat64 = f10_sup.shaderFloat64;
    f10_en.shaderInt16   = f10_sup.shaderInt16;

    VkPhysicalDeviceFeatures2 f2_sup, f2_en;
    VkPhysicalDeviceVulkan11Features f11_sup, f11_en;
    VkPhysicalDeviceVulkan12Features f12_sup, f12_en;
#ifdef VK_API_VERSION_1_3
    VkPhysicalDeviceVulkan13Features f13_sup, f13_en;
    memset(&f13_sup, 0, sizeof(f13_sup));
    memset(&f13_en, 0, sizeof(f13_en));
#endif
    memset(&f2_sup, 0, sizeof(f2_sup));
    memset(&f2_en, 0, sizeof(f2_en));
    memset(&f11_sup, 0, sizeof(f11_sup));
    memset(&f11_en, 0, sizeof(f11_en));
    memset(&f12_sup, 0, sizeof(f12_sup));
    memset(&f12_en, 0, sizeof(f12_en));

    void *dci_pnext = NULL;
    if (info->props.apiVersion >= VK_API_VERSION_1_2) {
        f2_sup.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f11_sup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        f12_sup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f2_sup.pNext  = &f11_sup;
        f11_sup.pNext = &f12_sup;
#ifdef VK_API_VERSION_1_3
        if (info->props.apiVersion >= VK_API_VERSION_1_3) {
            f13_sup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
            f12_sup.pNext = &f13_sup;
        }
#endif
        g_vk.GetPhysicalDeviceFeatures2(info->phys, &f2_sup);

        f2_en.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2_en.features = f10_en;
        f11_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        f12_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f11_en.storageBuffer16BitAccess = f11_sup.storageBuffer16BitAccess;
        f12_en.shaderFloat16            = f12_sup.shaderFloat16;
        f12_en.shaderInt8               = f12_sup.shaderInt8;
        f12_en.storageBuffer8BitAccess  = f12_sup.storageBuffer8BitAccess;
        f2_en.pNext  = &f11_en;
        f11_en.pNext = &f12_en;
#ifdef VK_API_VERSION_1_3
        if (info->props.apiVersion >= VK_API_VERSION_1_3) {
            f13_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
            f13_en.shaderIntegerDotProduct = f13_sup.shaderIntegerDotProduct;
            f12_en.pNext = &f13_en;
        }
#endif
        dci_pnext = &f2_en;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci;
    memset(&qci, 0, sizeof(qci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = info->compute_qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    const char *dev_exts[2];
    uint32_t ndev_exts = 0;
    if (has_portability_subset)
        dev_exts[ndev_exts++] = "VK_KHR_portability_subset";

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = dci_pnext;
    dci.pEnabledFeatures = dci_pnext ? NULL : &f10_en;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = ndev_exts;
    dci.ppEnabledExtensionNames = ndev_exts ? dev_exts : NULL;

    if (g_vk.CreateDevice(info->phys, &dci, NULL, &vc->dev) != VK_SUCCESS) {
        dci.pNext = NULL;
        dci.pEnabledFeatures = &f10_en;
        if (g_vk.CreateDevice(info->phys, &dci, NULL, &vc->dev) != VK_SUCCESS) {
            free(vc);
            return KUDA_ERROR_NO_DEVICE;
        }
    }

    int want_ts = (info->timestamp_valid_bits > 0 &&
                   info->props.limits.timestampComputeAndGraphics &&
                   info->props.limits.timestampPeriod > 0.0f);
    if (vk_load_device_fns(vc->dev, &vc->fn, want_ts) != 0) {
        vk_destroy_ctx_resources(vc);
        return KUDA_ERROR_UNKNOWN;
    }
    vc->fn.GetDeviceQueue(vc->dev, info->compute_qfam, 0, &vc->queue);

    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = info->compute_qfam;
    if (vc->fn.CreateCommandPool(vc->dev, &cpci, NULL, &vc->cmd_pool) != VK_SUCCESS) {
        vk_destroy_ctx_resources(vc);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }

    VkCommandBuffer cbs[3];
    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = vc->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 3;
    if (vc->fn.AllocateCommandBuffers(vc->dev, &cbai, cbs) != VK_SUCCESS) {
        vk_destroy_ctx_resources(vc);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }
    vc->imm_cb = cbs[0];
    vc->pipe_cb[0] = cbs[1];
    vc->pipe_cb[1] = cbs[2];

    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vc->fn.CreateFence(vc->dev, &fci, NULL, &vc->imm_fence) != VK_SUCCESS ||
        vc->fn.CreateFence(vc->dev, &fci, NULL, &vc->pipe_fence[0]) != VK_SUCCESS ||
        vc->fn.CreateFence(vc->dev, &fci, NULL, &vc->pipe_fence[1]) != VK_SUCCESS) {
        vk_destroy_ctx_resources(vc);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }

    VkDescriptorPoolSize psz = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4u * VK_KUDA_MAX_SSBO };
    VkDescriptorPoolCreateInfo dpci;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 4u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &psz;
    if (vc->fn.CreateDescriptorPool(vc->dev, &dpci, NULL, &vc->imm_desc_pool) != VK_SUCCESS) {
        vk_destroy_ctx_resources(vc);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }

    /* In-memory pipeline cache; optional disk backing via KUDA_VK_CACHE_DIR. */
    {
        uint8_t *blob = NULL;
        size_t blob_sz = 0;
        const char *cdir = getenv("KUDA_VK_CACHE_DIR");
        if (cdir && cdir[0]) {
            snprintf(vc->pipe_cache_path, sizeof(vc->pipe_cache_path),
                     "%s/kuda_vk_pc_%04x_%04x_%02x%02x%02x%02x.bin",
                     cdir, info->props.vendorID, info->props.deviceID,
                     info->props.pipelineCacheUUID[0],
                     info->props.pipelineCacheUUID[1],
                     info->props.pipelineCacheUUID[2],
                     info->props.pipelineCacheUUID[3]);
            FILE *fp = fopen(vc->pipe_cache_path, "rb");
            if (fp) {
                if (fseek(fp, 0, SEEK_END) == 0) {
                    long sz = ftell(fp);
                    if (sz > 0 && sz <= (16L << 20) && fseek(fp, 0, SEEK_SET) == 0) {
                        blob = (uint8_t *)malloc((size_t)sz);
                        if (blob && fread(blob, 1, (size_t)sz, fp) == (size_t)sz)
                            blob_sz = (size_t)sz;
                        else {
                            free(blob);
                            blob = NULL;
                        }
                    }
                }
                fclose(fp);
            }
        }
        VkPipelineCacheCreateInfo pcci;
        memset(&pcci, 0, sizeof(pcci));
        pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        pcci.initialDataSize = blob_sz;
        pcci.pInitialData = blob;
        if (vc->fn.CreatePipelineCache(vc->dev, &pcci, NULL, &vc->pipe_cache) != VK_SUCCESS)
            vc->pipe_cache = VK_NULL_HANDLE;
        free(blob);
    }

    if (want_ts && vc->fn.CreateQueryPool && vc->fn.CmdResetQueryPool &&
        vc->fn.CmdWriteTimestamp && vc->fn.GetQueryPoolResults) {
        VkQueryPoolCreateInfo qpci;
        memset(&qpci, 0, sizeof(qpci));
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = KUDA_VK_QUERY_CAP;
        if (vc->fn.CreateQueryPool(vc->dev, &qpci, NULL, &vc->ts_pool) != VK_SUCCESS)
            vc->ts_pool = VK_NULL_HANDLE;
    }

    /* 64-byte zeroed dummy SSBO bound for NULL pointer kernel arguments. */
    if (create_buffer_ex(vc, 64,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         0, &vc->dummy_buf, &vc->dummy_mem) == 0) {
        void *p = NULL;
        if (vc->fn.MapMemory(vc->dev, vc->dummy_mem, 0, 64, 0, &p) == VK_SUCCESS) {
            memset(p, 0, 64);
            vc->fn.UnmapMemory(vc->dev, vc->dummy_mem);
        }
    } else if (create_device_buffer(vc, 64,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    &vc->dummy_buf, &vc->dummy_mem, NULL) != 0) {
        vk_destroy_ctx_resources(vc);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }

    ctx->be_priv = vc;
    return KUDA_SUCCESS;
}

static CUresult vk_stream_sync(CUcontext ctx, CUstream s);

static CUresult vk_flush_all_streams(CUcontext ctx)
{
    for (CUstream s = ctx->streams; s; s = s->next) {
        CUresult r = vk_stream_sync(ctx, s);
        if (r != KUDA_SUCCESS)
            return r;
    }
    return KUDA_SUCCESS;
}

static CUresult vk_ctx_sync(CUcontext ctx)
{
    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    CUresult r = vk_flush_all_streams(ctx);
    if (r != KUDA_SUCCESS)
        return r;
    return vc->fn.QueueWaitIdle(vc->queue) == VK_SUCCESS
               ? KUDA_SUCCESS : KUDA_ERROR_LAUNCH_FAILED;
}

static CUresult vk_ctx_destroy(CUcontext ctx)
{
    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    ctx->be_priv = NULL;
    vk_destroy_ctx_resources(vc);
    return KUDA_SUCCESS;
}

/* ---- Sorted O(log N) allocation table & memory transfers ---------------- */

static struct vk_alloc *find_alloc(struct vk_ctx *vc, CUdeviceptr ptr,
                                   size_t *out_off, size_t *out_idx)
{
    size_t lo = 0, hi = vc->nallocs;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        struct vk_alloc *a = &vc->allocs[mid];
        if (ptr < a->va_base) {
            hi = mid;
        } else if (ptr >= a->va_base + a->size) {
            lo = mid + 1u;
        } else {
            if (out_off)
                *out_off = (size_t)(ptr - a->va_base);
            if (out_idx)
                *out_idx = mid;
            return a;
        }
    }
    return NULL;
}

static CUresult vk_mem_alloc(CUcontext ctx, CUdeviceptr *dptr, size_t bytes)
{
    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    if (bytes > vc->info->total_mem - vc->used_bytes)
        return KUDA_ERROR_OUT_OF_MEMORY;

    if (vc->nallocs == vc->cap_allocs) {
        size_t new_cap = vc->cap_allocs ? vc->cap_allocs * 2u : 64u;
        struct vk_alloc *na = (struct vk_alloc *)realloc(vc->allocs,
                                                         new_cap * sizeof(*na));
        if (!na)
            return KUDA_ERROR_OUT_OF_MEMORY;
        vc->allocs = na;
        vc->cap_allocs = new_cap;
    }

    /* Word-pad SSBO size to a 4-byte multiple (min 64B) so 32-bit word loads
     * in GLSL never straddle buffer end under robustBufferAccess. */
    size_t vk_bytes = (bytes + 3u) & ~(size_t)3u;
    if (vk_bytes < 64u)
        vk_bytes = 64u;

    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    int host_vis = 0;
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (create_device_buffer(vc, vk_bytes, usage, &buf, &mem, &host_vis) != 0)
        return KUDA_ERROR_OUT_OF_MEMORY;

    uint64_t va = vc->next_va;
    vc->next_va += ((uint64_t)vk_bytes + 65535ULL) & ~65535ULL;
    vc->next_va += 65536ULL; /* 64 KiB guard gap between allocations */

    struct vk_alloc *a = &vc->allocs[vc->nallocs++];
    a->va_base = (CUdeviceptr)va;
    a->size = bytes;
    a->vk_size = vk_bytes;
    a->gen = vc->next_gen++;
    a->buf = buf;
    a->mem = mem;
    a->host_visible = host_vis;

    vc->used_bytes += bytes;
    *dptr = (CUdeviceptr)va;
    return KUDA_SUCCESS;
}

static CUresult vk_mem_free(CUcontext ctx, CUdeviceptr dptr)
{
    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    size_t off = 0, idx = 0;
    struct vk_alloc *a = find_alloc(vc, dptr, &off, &idx);
    if (!a || off != 0)
        return KUDA_ERROR_INVALID_VALUE;

    CUresult sr = vk_flush_all_streams(ctx);
    if (sr != KUDA_SUCCESS)
        return sr;

    vc->fn.DestroyBuffer(vc->dev, a->buf, NULL);
    vc->fn.FreeMemory(vc->dev, a->mem, NULL);
    vc->used_bytes -= a->size;
    if (idx + 1u < vc->nallocs) {
        memmove(&vc->allocs[idx], &vc->allocs[idx + 1u],
                (vc->nallocs - idx - 1u) * sizeof(vc->allocs[0]));
    }
    vc->nallocs--;
    return KUDA_SUCCESS;
}

static CUresult vk_mem_info(CUcontext ctx, size_t *free_out, size_t *total_out)
{
    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    *total_out = vc->info->total_mem;
    *free_out  = vc->info->total_mem - vc->used_bytes;
    return KUDA_SUCCESS;
}

static int submit_copy_slot(struct vk_ctx *vc, int slot,
                            VkBuffer src, VkDeviceSize src_off,
                            VkBuffer dst, VkDeviceSize dst_off,
                            VkDeviceSize size)
{
    vc->fn.ResetCommandBuffer(vc->pipe_cb[slot], 0);
    vc->fn.ResetFences(vc->dev, 1, &vc->pipe_fence[slot]);

    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vc->fn.BeginCommandBuffer(vc->pipe_cb[slot], &bi) != VK_SUCCESS)
        return -1;

    VkBufferCopy region = { src_off, dst_off, size };
    vc->fn.CmdCopyBuffer(vc->pipe_cb[slot], src, dst, 1, &region);
    if (vc->fn.EndCommandBuffer(vc->pipe_cb[slot]) != VK_SUCCESS)
        return -1;

    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &vc->pipe_cb[slot];
    return vc->fn.QueueSubmit(vc->queue, 1, &si, vc->pipe_fence[slot]) == VK_SUCCESS ? 0 : -1;
}

static int wait_copy_slot(struct vk_ctx *vc, int slot)
{
    return vc->fn.WaitForFences(vc->dev, 1, &vc->pipe_fence[slot],
                                VK_TRUE, KUDA_VK_FENCE_TIMEOUT) == VK_SUCCESS ? 0 : -1;
}

static int ensure_staging_up(struct vk_ctx *vc, size_t need)
{
    if (need > KUDA_VK_STG_MAX)
        need = KUDA_VK_STG_MAX;
    if (vc->stg_up_buf && vc->stg_up_size >= need)
        return 0;
    if (vc->stg_up_ptr) {
        vc->fn.UnmapMemory(vc->dev, vc->stg_up_mem);
        vc->stg_up_ptr = NULL;
    }
    if (vc->stg_up_buf) {
        vc->fn.DestroyBuffer(vc->dev, vc->stg_up_buf, NULL);
        vc->stg_up_buf = VK_NULL_HANDLE;
    }
    if (vc->stg_up_mem) {
        vc->fn.FreeMemory(vc->dev, vc->stg_up_mem, NULL);
        vc->stg_up_mem = VK_NULL_HANDLE;
    }
    vc->stg_up_size = 0;

    size_t sz = need < (4u * 1024u * 1024u) ? (4u * 1024u * 1024u) : need;
    if (sz > KUDA_VK_STG_MAX)
        sz = KUDA_VK_STG_MAX;

    if (create_buffer_ex(vc, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                         &vc->stg_up_buf, &vc->stg_up_mem) != 0 &&
        create_buffer_ex(vc, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         0, &vc->stg_up_buf, &vc->stg_up_mem) != 0)
        return -1;

    if (vc->fn.MapMemory(vc->dev, vc->stg_up_mem, 0, sz, 0, &vc->stg_up_ptr) != VK_SUCCESS) {
        vc->fn.DestroyBuffer(vc->dev, vc->stg_up_buf, NULL);
        vc->fn.FreeMemory(vc->dev, vc->stg_up_mem, NULL);
        vc->stg_up_buf = VK_NULL_HANDLE;
        vc->stg_up_mem = VK_NULL_HANDLE;
        return -1;
    }
    vc->stg_up_size = sz;
    return 0;
}

static int ensure_staging_dn(struct vk_ctx *vc, size_t need)
{
    if (need > KUDA_VK_STG_MAX)
        need = KUDA_VK_STG_MAX;
    if (vc->stg_dn_buf && vc->stg_dn_size >= need)
        return 0;
    if (vc->stg_dn_ptr) {
        vc->fn.UnmapMemory(vc->dev, vc->stg_dn_mem);
        vc->stg_dn_ptr = NULL;
    }
    if (vc->stg_dn_buf) {
        vc->fn.DestroyBuffer(vc->dev, vc->stg_dn_buf, NULL);
        vc->stg_dn_buf = VK_NULL_HANDLE;
    }
    if (vc->stg_dn_mem) {
        vc->fn.FreeMemory(vc->dev, vc->stg_dn_mem, NULL);
        vc->stg_dn_mem = VK_NULL_HANDLE;
    }
    vc->stg_dn_size = 0;

    size_t sz = need < (4u * 1024u * 1024u) ? (4u * 1024u * 1024u) : need;
    if (sz > KUDA_VK_STG_MAX)
        sz = KUDA_VK_STG_MAX;

    if (create_buffer_ex(vc, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                         &vc->stg_dn_buf, &vc->stg_dn_mem) != 0 &&
        create_buffer_ex(vc, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                         &vc->stg_dn_buf, &vc->stg_dn_mem) != 0 &&
        create_buffer_ex(vc, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         0, &vc->stg_dn_buf, &vc->stg_dn_mem) != 0)
        return -1;

    if (vc->fn.MapMemory(vc->dev, vc->stg_dn_mem, 0, sz, 0, &vc->stg_dn_ptr) != VK_SUCCESS) {
        vc->fn.DestroyBuffer(vc->dev, vc->stg_dn_buf, NULL);
        vc->fn.FreeMemory(vc->dev, vc->stg_dn_mem, NULL);
        vc->stg_dn_buf = VK_NULL_HANDLE;
        vc->stg_dn_mem = VK_NULL_HANDLE;
        return -1;
    }
    vc->stg_dn_size = sz;
    return 0;
}

static CUresult vk_memcpy_h2d(CUcontext ctx, CUdeviceptr dst, const void *src, size_t n)
{
    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    size_t off = 0;
    struct vk_alloc *a = find_alloc(vc, dst, &off, NULL);
    if (!a || n > a->size - off)
        return KUDA_ERROR_INVALID_VALUE;
    if (n == 0)
        return KUDA_SUCCESS;

    CUresult sr = vk_flush_all_streams(ctx);
    if (sr != KUDA_SUCCESS)
        return sr;

    if (a->host_visible) {
        void *p = NULL;
        if (vc->fn.MapMemory(vc->dev, a->mem, off, n, 0, &p) != VK_SUCCESS)
            return KUDA_ERROR_OUT_OF_MEMORY;
        memcpy(p, src, n);
        vc->fn.UnmapMemory(vc->dev, a->mem);
        return KUDA_SUCCESS;
    }

    if (n <= KUDA_VK_STG_CHUNK) {
        if (ensure_staging_up(vc, n) != 0)
            return KUDA_ERROR_OUT_OF_MEMORY;
        memcpy(vc->stg_up_ptr, src, n);
        if (submit_copy_slot(vc, 0, vc->stg_up_buf, 0, a->buf, off, n) != 0 ||
            wait_copy_slot(vc, 0) != 0)
            return KUDA_ERROR_LAUNCH_FAILED;
        return KUDA_SUCCESS;
    }

    /* Double-buffered ping-pong staging overlaps CPU memcpy with GPU DMA. */
    if (ensure_staging_up(vc, KUDA_VK_STG_TOTAL) != 0)
        return KUDA_ERROR_OUT_OF_MEMORY;
    const uint8_t *s = (const uint8_t *)src;
    uint8_t *stg = (uint8_t *)vc->stg_up_ptr;
    int busy[2] = { 0, 0 };
    int slot = 0;
    size_t done = 0;
    while (done < n) {
        size_t chunk = n - done;
        if (chunk > KUDA_VK_STG_CHUNK)
            chunk = KUDA_VK_STG_CHUNK;
        if (busy[slot]) {
            if (wait_copy_slot(vc, slot) != 0)
                return KUDA_ERROR_LAUNCH_FAILED;
            busy[slot] = 0;
        }
        size_t slot_off = (size_t)slot * KUDA_VK_STG_CHUNK;
        memcpy(stg + slot_off, s + done, chunk);
        if (submit_copy_slot(vc, slot, vc->stg_up_buf, slot_off,
                             a->buf, off + done, chunk) != 0)
            return KUDA_ERROR_LAUNCH_FAILED;
        busy[slot] = 1;
        done += chunk;
        slot ^= 1;
    }
    for (int k = 0; k < 2; k++) {
        if (busy[k] && wait_copy_slot(vc, k) != 0)
            return KUDA_ERROR_LAUNCH_FAILED;
    }
    return KUDA_SUCCESS;
}

static CUresult vk_memcpy_d2h(CUcontext ctx, void *dst, CUdeviceptr src, size_t n)
{
    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    size_t off = 0;
    struct vk_alloc *a = find_alloc(vc, src, &off, NULL);
    if (!a || n > a->size - off)
        return KUDA_ERROR_INVALID_VALUE;
    if (n == 0)
        return KUDA_SUCCESS;

    CUresult sr = vk_flush_all_streams(ctx);
    if (sr != KUDA_SUCCESS)
        return sr;

    if (a->host_visible) {
        void *p = NULL;
        if (vc->fn.MapMemory(vc->dev, a->mem, off, n, 0, &p) != VK_SUCCESS)
            return KUDA_ERROR_OUT_OF_MEMORY;
        memcpy(dst, p, n);
        vc->fn.UnmapMemory(vc->dev, a->mem);
        return KUDA_SUCCESS;
    }

    if (n <= KUDA_VK_STG_CHUNK) {
        if (ensure_staging_dn(vc, n) != 0)
            return KUDA_ERROR_OUT_OF_MEMORY;
        if (submit_copy_slot(vc, 0, a->buf, off, vc->stg_dn_buf, 0, n) != 0 ||
            wait_copy_slot(vc, 0) != 0)
            return KUDA_ERROR_LAUNCH_FAILED;
        memcpy(dst, vc->stg_dn_ptr, n);
        return KUDA_SUCCESS;
    }

    if (ensure_staging_dn(vc, KUDA_VK_STG_TOTAL) != 0)
        return KUDA_ERROR_OUT_OF_MEMORY;
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *stg = (const uint8_t *)vc->stg_dn_ptr;
    size_t first = n < KUDA_VK_STG_CHUNK ? n : KUDA_VK_STG_CHUNK;
    if (submit_copy_slot(vc, 0, a->buf, off, vc->stg_dn_buf, 0, first) != 0)
        return KUDA_ERROR_LAUNCH_FAILED;

    size_t done = 0;
    int slot = 0;
    while (done < n) {
        size_t chunk = n - done;
        if (chunk > KUDA_VK_STG_CHUNK)
            chunk = KUDA_VK_STG_CHUNK;
        size_t next_off = done + chunk;
        int next_slot = slot ^ 1;
        if (next_off < n) {
            size_t next_chunk = n - next_off;
            if (next_chunk > KUDA_VK_STG_CHUNK)
                next_chunk = KUDA_VK_STG_CHUNK;
            if (submit_copy_slot(vc, next_slot, a->buf, off + next_off,
                                 vc->stg_dn_buf,
                                 (size_t)next_slot * KUDA_VK_STG_CHUNK,
                                 next_chunk) != 0)
                return KUDA_ERROR_LAUNCH_FAILED;
        }
        if (wait_copy_slot(vc, slot) != 0)
            return KUDA_ERROR_LAUNCH_FAILED;
        memcpy(d + done, stg + (size_t)slot * KUDA_VK_STG_CHUNK, chunk);
        done = next_off;
        slot = next_slot;
    }
    return KUDA_SUCCESS;
}

static CUresult vk_memcpy_d2d(CUcontext ctx, CUdeviceptr dst, CUdeviceptr src, size_t n)
{
    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    size_t dst_off = 0, src_off = 0;
    struct vk_alloc *da = find_alloc(vc, dst, &dst_off, NULL);
    struct vk_alloc *sa = find_alloc(vc, src, &src_off, NULL);
    if (!da || !sa || n > da->size - dst_off || n > sa->size - src_off)
        return KUDA_ERROR_INVALID_VALUE;
    if (n == 0 || (da == sa && dst_off == src_off))
        return KUDA_SUCCESS;

    /* Overlapping intra-buffer copy: bounce safely to preserve memmove semantics. */
    if (da == sa && src_off < dst_off + n && dst_off < src_off + n) {
        uint8_t *tmp = (uint8_t *)malloc(n);
        if (!tmp)
            return KUDA_ERROR_OUT_OF_MEMORY;
        CUresult r = vk_memcpy_d2h(ctx, tmp, src, n);
        if (r == KUDA_SUCCESS)
            r = vk_memcpy_h2d(ctx, dst, tmp, n);
        free(tmp);
        return r;
    }

    CUresult sr = vk_flush_all_streams(ctx);
    if (sr != KUDA_SUCCESS)
        return sr;
    if (submit_copy_slot(vc, 0, sa->buf, src_off, da->buf, dst_off, n) != 0 ||
        wait_copy_slot(vc, 0) != 0)
        return KUDA_ERROR_LAUNCH_FAILED;
    return KUDA_SUCCESS;
}

static CUresult vk_memset_d8(CUcontext ctx, CUdeviceptr dst, unsigned char v, size_t n)
{
    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    size_t off = 0;
    struct vk_alloc *a = find_alloc(vc, dst, &off, NULL);
    if (!a || n > a->size - off)
        return KUDA_ERROR_INVALID_VALUE;
    if (n == 0)
        return KUDA_SUCCESS;

    if ((off & 3u) == 0 && (n & 3u) == 0) {
        uint32_t w = (uint32_t)v;
        w |= w << 8;
        w |= w << 16;
        return ctx->be->memset_d32(ctx, dst, w, n / 4u);
    }

    uint8_t *tmp = (uint8_t *)malloc(n);
    if (!tmp)
        return KUDA_ERROR_OUT_OF_MEMORY;
    memset(tmp, v, n);
    CUresult r = vk_memcpy_h2d(ctx, dst, tmp, n);
    free(tmp);
    return r;
}

static CUresult vk_memset_d32(CUcontext ctx, CUdeviceptr dst, unsigned int v, size_t n)
{
    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    if ((dst & 3ULL) != 0 || n > SIZE_MAX / 4u)
        return KUDA_ERROR_INVALID_VALUE;
    size_t bytes = n * 4u;
    size_t off = 0;
    struct vk_alloc *a = find_alloc(vc, dst, &off, NULL);
    if (!a || (off & 3u) != 0 || bytes > a->size - off)
        return KUDA_ERROR_INVALID_VALUE;
    if (n == 0)
        return KUDA_SUCCESS;

    CUresult sr = vk_flush_all_streams(ctx);
    if (sr != KUDA_SUCCESS)
        return sr;

    if (a->host_visible) {
        void *p = NULL;
        if (vc->fn.MapMemory(vc->dev, a->mem, off, bytes, 0, &p) != VK_SUCCESS)
            return KUDA_ERROR_OUT_OF_MEMORY;
        uint32_t *w = (uint32_t *)p;
        for (size_t i = 0; i < n; i++)
            w[i] = (uint32_t)v;
        vc->fn.UnmapMemory(vc->dev, a->mem);
        return KUDA_SUCCESS;
    }

    vc->fn.ResetCommandBuffer(vc->imm_cb, 0);
    vc->fn.ResetFences(vc->dev, 1, &vc->imm_fence);

    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vc->fn.BeginCommandBuffer(vc->imm_cb, &bi) != VK_SUCCESS)
        return KUDA_ERROR_LAUNCH_FAILED;
    vc->fn.CmdFillBuffer(vc->imm_cb, a->buf, off, bytes, (uint32_t)v);
    if (vc->fn.EndCommandBuffer(vc->imm_cb) != VK_SUCCESS)
        return KUDA_ERROR_LAUNCH_FAILED;

    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &vc->imm_cb;
    VkResult vr = vc->fn.QueueSubmit(vc->queue, 1, &si, vc->imm_fence);
    if (vr == VK_SUCCESS)
        vr = vc->fn.WaitForFences(vc->dev, 1, &vc->imm_fence,
                                  VK_TRUE, KUDA_VK_FENCE_TIMEOUT);
    return vr == VK_SUCCESS ? KUDA_SUCCESS : KUDA_ERROR_LAUNCH_FAILED;
}

/* ---- Module loading & SPIR-V inspection --------------------------------- */

/* Scan SPIR-V decorations to identify SSBO bindings marked NonWritable
 * (`readonly buffer` in kudacc GLSL codegen). */
static uint32_t scan_spv_readonly_mask(const uint32_t *words, size_t nwords)
{
    if (nwords < 5 || words[0] != 0x07230203u)
        return 0;
    uint32_t bound = words[3];
    if (bound == 0 || bound > 65536u)
        return 0;

    int16_t  *bind_of  = (int16_t *)malloc((size_t)bound * sizeof(*bind_of));
    uint8_t  *nonwr    = (uint8_t *)calloc((size_t)bound, 1);
    uint32_t *pointee  = (uint32_t *)calloc((size_t)bound, sizeof(*pointee));
    uint32_t *vartype  = (uint32_t *)calloc((size_t)bound, sizeof(*vartype));
    if (!bind_of || !nonwr || !pointee || !vartype) {
        free(bind_of);
        free(nonwr);
        free(pointee);
        free(vartype);
        return 0;
    }
    for (uint32_t i = 0; i < bound; i++)
        bind_of[i] = -1;

    size_t off = 5;
    while (off < nwords) {
        uint32_t w0 = words[off];
        uint32_t wc = w0 >> 16;
        uint32_t op = w0 & 0xffffu;
        if (wc == 0 || off + wc > nwords)
            break;
        if (op == 71u && wc == 4u && words[off + 2] == 34u) {
            /* OpDecorate %target Binding B */
            uint32_t id = words[off + 1];
            uint32_t b  = words[off + 3];
            if (id < bound && b < VK_KUDA_MAX_SSBO)
                bind_of[id] = (int16_t)b;
        } else if (op == 71u && wc == 3u && words[off + 2] == 24u) {
            /* OpDecorate %target NonWritable */
            uint32_t id = words[off + 1];
            if (id < bound)
                nonwr[id] = 1;
        } else if (op == 72u && wc == 4u && words[off + 3] == 24u) {
            /* OpMemberDecorate %struct_type member NonWritable */
            uint32_t id = words[off + 1];
            if (id < bound)
                nonwr[id] = 1;
        } else if (op == 32u && wc == 4u) {
            /* OpTypePointer %res storage_class %pointee_type */
            uint32_t id = words[off + 1];
            if (id < bound)
                pointee[id] = words[off + 3];
        } else if (op == 59u && wc >= 4u) {
            /* OpVariable %ptr_type %res storage_class */
            uint32_t id = words[off + 2];
            if (id < bound)
                vartype[id] = words[off + 1];
        }
        off += wc;
    }

    uint32_t mask = 0;
    for (uint32_t id = 1; id < bound; id++) {
        if (bind_of[id] >= 0) {
            uint32_t b = (uint32_t)bind_of[id];
            uint32_t vt = vartype[id];
            uint32_t pt = (vt < bound) ? pointee[vt] : 0;
            if (nonwr[id] || (pt < bound && nonwr[pt]))
                mask |= (1u << b);
        }
    }

    free(bind_of);
    free(nonwr);
    free(pointee);
    free(vartype);
    return mask;
}

static CUresult vk_module_load_image(CUmodule mod, const void *image,
                                     size_t size_hint)
{
    if (!image)
        return KUDA_ERROR_INVALID_VALUE;

    size_t sz = size_hint;
    if (sz == (size_t)-1) {
        sz = vk_kuda_image_size(image, VK_KUDA_MAX_BYTES);
        if (sz == 0)
            return KUDA_ERROR_INVALID_IMAGE;
    }

    struct vk_kuda_header hdr;
    if (vk_kuda_validate(image, sz, &hdr) != VK_KUDA_OK)
        return KUDA_ERROR_INVALID_IMAGE;
    if (hdr.kernel_count == 0 || hdr.kernel_count > KUDA_MAX_KERNELS)
        return KUDA_ERROR_INVALID_IMAGE;

    uint8_t *copy = (uint8_t *)malloc(sz);
    struct vk_mod_priv *mp = (struct vk_mod_priv *)calloc(1, sizeof(*mp));
    struct vk_func_priv *fps =
        (struct vk_func_priv *)calloc(hdr.kernel_count, sizeof(*fps));
    if (!copy || !mp || !fps) {
        free(copy);
        free(mp);
        free(fps);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }
    memcpy(copy, image, sz);
    mp->nfuncs = hdr.kernel_count;
    mp->funcs = fps;

    mod->nkernels = (int)hdr.kernel_count;
    mod->arch = (int)KFATBIN_ARCH_VK;
    for (uint32_t i = 0; i < hdr.kernel_count; i++) {
        struct vk_func_priv *fp = &fps[i];
        size_t spv_len = 0;
        if (vk_kuda_get_kernel(copy, sz, i, &fp->rec, &fp->spv_ptr, &spv_len) != VK_KUDA_OK ||
            fp->rec.nparams > KUDA_MAX_PARAMS) {
            free(fps);
            free(mp);
            free(copy);
            return KUDA_ERROR_INVALID_IMAGE;
        }

        struct kuda_kernel_info *ki = &mod->kernels[i];
        memset(ki, 0, sizeof(*ki));
        snprintf(ki->name, sizeof(ki->name), "%.*s",
                 (int)sizeof(ki->name) - 1, fp->rec.name);
        ki->nparams = fp->rec.nparams;
        ki->param_base = 0x160;
        ki->shared_size = fp->rec.shared_size;
        unsigned end_off = 0;
        for (uint16_t p = 0; p < fp->rec.nparams; p++) {
            ki->params[p].ordinal = fp->rec.params[p].ordinal;
            ki->params[p].offset  = fp->rec.params[p].offset;
            ki->params[p].size    = fp->rec.params[p].size;
            unsigned e = (unsigned)fp->rec.params[p].offset +
                         (unsigned)fp->rec.params[p].size;
            if (e > end_off)
                end_off = e;
        }
        ki->param_total = (uint16_t)align_up_u(end_off, 4u);
    }

    mod->image_copy = copy;
    mod->image_size = sz;
    mod->be_priv = mp;
    return KUDA_SUCCESS;
}

static CUresult vk_module_load(CUmodule mod)
{
    (void)mod;
    return KUDA_ERROR_NOT_SUPPORTED;
}

static CUresult vk_module_unload(CUmodule mod)
{
    struct vk_ctx *vc = (struct vk_ctx *)mod->ctx->be_priv;
    struct vk_mod_priv *mp = (struct vk_mod_priv *)mod->be_priv;
    if (!mp)
        return KUDA_SUCCESS;

    if (vc && vc->dev) {
        vk_flush_all_streams(mod->ctx);
        for (uint32_t i = 0; i < mp->nfuncs; i++) {
            struct vk_func_priv *fp = &mp->funcs[i];
            for (int p = 0; p < fp->npipes; p++) {
                if (fp->pipes[p].pipeline)
                    vc->fn.DestroyPipeline(vc->dev, fp->pipes[p].pipeline, NULL);
            }
            if (fp->pipe_layout)
                vc->fn.DestroyPipelineLayout(vc->dev, fp->pipe_layout, NULL);
            if (fp->ds_layout)
                vc->fn.DestroyDescriptorSetLayout(vc->dev, fp->ds_layout, NULL);
            if (fp->shader)
                vc->fn.DestroyShaderModule(vc->dev, fp->shader, NULL);
            free(fp->spv_aligned);
        }
    } else {
        for (uint32_t i = 0; i < mp->nfuncs; i++)
            free(mp->funcs[i].spv_aligned);
    }
    free(mp->funcs);
    free(mp);
    mod->be_priv = NULL;
    return KUDA_SUCCESS;
}

static struct vk_func_priv *resolve_vk_func(CUfunction f)
{
    if (!f || !f->mod)
        return NULL;
    struct vk_mod_priv *mp = (struct vk_mod_priv *)f->mod->be_priv;
    if (!mp)
        return NULL;
    ptrdiff_t idx = f->kernel - f->mod->kernels;
    if (idx < 0 || (uint32_t)idx >= mp->nfuncs)
        return NULL;
    return &mp->funcs[idx];
}

static int ensure_func_ready(struct vk_ctx *vc, struct vk_func_priv *fp)
{
    if (fp->shader)
        return 0;

    const uint32_t *code = NULL;
    if (((uintptr_t)fp->spv_ptr & 3u) == 0) {
        code = (const uint32_t *)fp->spv_ptr;
    } else {
        fp->spv_aligned = (uint32_t *)malloc(fp->rec.spv_bytes);
        if (!fp->spv_aligned)
            return -1;
        memcpy(fp->spv_aligned, fp->spv_ptr, fp->rec.spv_bytes);
        code = fp->spv_aligned;
    }
    fp->readonly_mask = scan_spv_readonly_mask(code, fp->rec.spv_bytes / 4u);

    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof(smci));
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = fp->rec.spv_bytes;
    smci.pCode = code;
    if (vc->fn.CreateShaderModule(vc->dev, &smci, NULL, &fp->shader) != VK_SUCCESS)
        return -1;

    if (fp->rec.pointer_count > 0) {
        VkDescriptorSetLayoutBinding bindings[VK_KUDA_MAX_SSBO];
        memset(bindings, 0, sizeof(bindings));
        for (uint32_t b = 0; b < fp->rec.pointer_count; b++) {
            bindings[b].binding = b;
            bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[b].descriptorCount = 1;
            bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci;
        memset(&dslci, 0, sizeof(dslci));
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = fp->rec.pointer_count;
        dslci.pBindings = bindings;
        if (vc->fn.CreateDescriptorSetLayout(vc->dev, &dslci, NULL,
                                             &fp->ds_layout) != VK_SUCCESS) {
            vc->fn.DestroyShaderModule(vc->dev, fp->shader, NULL);
            fp->shader = VK_NULL_HANDLE;
            return -1;
        }
    }

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, fp->rec.pc_bytes };
    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    if (fp->rec.pointer_count > 0) {
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &fp->ds_layout;
    }
    if (fp->rec.pc_bytes > 0) {
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
    }
    if (vc->fn.CreatePipelineLayout(vc->dev, &plci, NULL,
                                    &fp->pipe_layout) != VK_SUCCESS) {
        if (fp->ds_layout) {
            vc->fn.DestroyDescriptorSetLayout(vc->dev, fp->ds_layout, NULL);
            fp->ds_layout = VK_NULL_HANDLE;
        }
        vc->fn.DestroyShaderModule(vc->dev, fp->shader, NULL);
        fp->shader = VK_NULL_HANDLE;
        return -1;
    }
    return 0;
}

static VkPipeline get_or_create_pipeline(struct vk_ctx *vc,
                                         struct vk_func_priv *fp,
                                         uint32_t bx, uint32_t by, uint32_t bz)
{
    for (int i = 0; i < fp->npipes; i++) {
        if (fp->pipes[i].bx == bx && fp->pipes[i].by == by && fp->pipes[i].bz == bz)
            return fp->pipes[i].pipeline;
    }

    uint32_t spec_vals[3] = { bx, by, bz };
    VkSpecializationMapEntry entries[3] = {
        { 0, 0, 4 },
        { 1, 4, 4 },
        { 2, 8, 4 },
    };
    VkSpecializationInfo sinfo;
    memset(&sinfo, 0, sizeof(sinfo));
    sinfo.mapEntryCount = 3;
    sinfo.pMapEntries = entries;
    sinfo.dataSize = sizeof(spec_vals);
    sinfo.pData = spec_vals;

    VkComputePipelineCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = fp->shader;
    cpci.stage.pName = "main";
    cpci.stage.pSpecializationInfo = &sinfo;
    cpci.layout = fp->pipe_layout;

    VkPipeline pipe = VK_NULL_HANDLE;
    if (vc->fn.CreateComputePipelines(vc->dev, vc->pipe_cache, 1, &cpci,
                                      NULL, &pipe) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    vc->pipe_cache_dirty = 1;

    if (fp->npipes < KUDA_VK_PIPE_CACHE_CAP) {
        fp->pipes[fp->npipes].bx = bx;
        fp->pipes[fp->npipes].by = by;
        fp->pipes[fp->npipes].bz = bz;
        fp->pipes[fp->npipes].pipeline = pipe;
        fp->npipes++;
    } else {
        /* Evict slot 0 when specialization cache is full (safe after idle). */
        vc->fn.DeviceWaitIdle(vc->dev);
        vc->fn.DestroyPipeline(vc->dev, fp->pipes[0].pipeline, NULL);
        fp->pipes[0].bx = bx;
        fp->pipes[0].by = by;
        fp->pipes[0].bz = bz;
        fp->pipes[0].pipeline = pipe;
    }
    return pipe;
}

/* ---- Parameter extraction, barrier helpers & dispatch recording --------- */

static void emit_compute_barrier(struct vk_ctx *vc, VkCommandBuffer cb,
                                 VkPipelineStageFlags src_stage,
                                 VkAccessFlags src_access,
                                 VkPipelineStageFlags dst_stage,
                                 VkAccessFlags dst_access)
{
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    vc->fn.CmdPipelineBarrier(cb, src_stage, dst_stage, 0,
                              1, &mb, 0, NULL, 0, NULL);
}

static CUresult build_launch_bindings(struct vk_ctx *vc,
                                      const struct kuda_kernel_info *ki,
                                      const struct vk_func_priv *fp,
                                      const struct kuda_launch_cfg *cfg,
                                      VkDescriptorBufferInfo buf_infos[VK_KUDA_MAX_SSBO],
                                      VkWriteDescriptorSet writes[VK_KUDA_MAX_SSBO],
                                      uint8_t pc_data[VK_KUDA_MAX_PC * 4],
                                      uint64_t out_gens[VK_KUDA_MAX_SSBO],
                                      struct vk_bounce **out_local_bounces)
{
    *out_local_bounces = NULL;
    VkDeviceSize min_align = vc->info->props.limits.minStorageBufferOffsetAlignment;
    if (min_align < 4u)
        min_align = 4u;

    const uint8_t *win = (const uint8_t *)cfg->params;
    uint32_t null_mask = 0;

    for (uint32_t b = 0; b < fp->rec.pointer_count; b++) {
        uint16_t ord = fp->rec.pointer_ordinals[b];
        if (ord >= ki->nparams) {
            free_bounce_list(vc, out_local_bounces);
            return KUDA_ERROR_INVALID_IMAGE;
        }
        CUdeviceptr ptr = 0;
        if (win && ki->params[ord].size == sizeof(CUdeviceptr))
            memcpy(&ptr, win + ki->params[ord].offset, sizeof(ptr));

        if (ptr == 0) {
            null_mask |= (1u << b);
            buf_infos[b].buffer = vc->dummy_buf;
            buf_infos[b].offset = 0;
            buf_infos[b].range  = VK_WHOLE_SIZE;
            if (out_gens)
                out_gens[b] = 0;
        } else {
            size_t off = 0;
            struct vk_alloc *a = find_alloc(vc, ptr, &off, NULL);
            if (!a) {
                free_bounce_list(vc, out_local_bounces);
                return KUDA_ERROR_INVALID_VALUE;
            }
            if (out_gens)
                out_gens[b] = a->gen;

            if ((VkDeviceSize)off % min_align == 0) {
                buf_infos[b].buffer = a->buf;
                buf_infos[b].offset = (VkDeviceSize)off;
                buf_infos[b].range  = VK_WHOLE_SIZE;
            } else {
                size_t rem = a->size - off;
                size_t bsz = (rem + 3u) & ~(size_t)3u;
                if (bsz < 64u)
                    bsz = 64u;
                struct vk_bounce *bn =
                    (struct vk_bounce *)calloc(1, sizeof(*bn));
                if (!bn) {
                    free_bounce_list(vc, out_local_bounces);
                    return KUDA_ERROR_OUT_OF_MEMORY;
                }
                VkBufferUsageFlags busage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                            VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                if (create_device_buffer(vc, bsz, busage,
                                         &bn->tmp_buf, &bn->tmp_mem, NULL) != 0) {
                    free(bn);
                    free_bounce_list(vc, out_local_bounces);
                    return KUDA_ERROR_OUT_OF_MEMORY;
                }
                int is_ro = ((fp->rec.params[ord].flags & VK_KUDA_PARAM_READONLY) != 0) ||
                            ((fp->readonly_mask & (1u << b)) != 0);
                bn->src_buf = a->buf;
                bn->src_off = (VkDeviceSize)off;
                bn->bytes   = (VkDeviceSize)rem;
                bn->writeback = is_ro ? 0 : 1;
                bn->next = *out_local_bounces;
                *out_local_bounces = bn;

                buf_infos[b].buffer = bn->tmp_buf;
                buf_infos[b].offset = 0;
                buf_infos[b].range  = VK_WHOLE_SIZE;
            }
        }

        memset(&writes[b], 0, sizeof(writes[b]));
        writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstBinding = b;
        writes[b].descriptorCount = 1;
        writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[b].pBufferInfo = &buf_infos[b];
    }

    memset(pc_data, 0, VK_KUDA_MAX_PC * 4u);
    for (uint32_t i = 0; i < fp->rec.pc_count; i++) {
        const struct vk_kuda_pc_field *pf = &fp->rec.pc_fields[i];
        uint32_t v = 0;
        switch (pf->kind) {
        case VK_KUDA_PC_SCALAR:
            if (win && pf->param_ordinal < ki->nparams) {
                uint16_t sz = ki->params[pf->param_ordinal].size;
                uint16_t off = ki->params[pf->param_ordinal].offset;
                if (sz > 4u)
                    sz = 4u;
                memcpy(&v, win + off, sz);
            }
            break;
        case VK_KUDA_PC_GDIM_X:    v = cfg->grid[0];  break;
        case VK_KUDA_PC_GDIM_Y:    v = cfg->grid[1];  break;
        case VK_KUDA_PC_GDIM_Z:    v = cfg->grid[2];  break;
        case VK_KUDA_PC_BDIM_X:    v = cfg->block[0]; break;
        case VK_KUDA_PC_BDIM_Y:    v = cfg->block[1]; break;
        case VK_KUDA_PC_BDIM_Z:    v = cfg->block[2]; break;
        case VK_KUDA_PC_NULL_MASK: v = null_mask;     break;
        default: break;
        }
        if (pf->offset + 4u <= VK_KUDA_MAX_PC * 4u)
            memcpy(pc_data + pf->offset, &v, 4u);
    }
    return KUDA_SUCCESS;
}

static void record_dispatch_node(struct vk_ctx *vc, VkCommandBuffer cb,
                                 const struct vk_func_priv *fp,
                                 VkPipeline pipe, VkDescriptorSet dset,
                                 const uint8_t pc_data[VK_KUDA_MAX_PC * 4],
                                 const unsigned grid[3],
                                 struct vk_bounce *local_bounces,
                                 int need_pre_barrier)
{
    if (local_bounces) {
        if (need_pre_barrier) {
            emit_compute_barrier(vc, cb,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_ACCESS_TRANSFER_READ_BIT);
        }
        for (struct vk_bounce *bn = local_bounces; bn; bn = bn->next) {
            VkBufferCopy cp = { bn->src_off, 0, bn->bytes };
            vc->fn.CmdCopyBuffer(cb, bn->src_buf, bn->tmp_buf, 1, &cp);
        }
        emit_compute_barrier(vc, cb,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    } else if (need_pre_barrier) {
        emit_compute_barrier(vc, cb,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    vc->fn.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    if (fp->rec.pointer_count > 0) {
        vc->fn.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     fp->pipe_layout, 0, 1, &dset, 0, NULL);
    }
    if (fp->rec.pc_bytes > 0) {
        vc->fn.CmdPushConstants(cb, fp->pipe_layout,
                                VK_SHADER_STAGE_COMPUTE_BIT,
                                0, fp->rec.pc_bytes, pc_data);
    }
    vc->fn.CmdDispatch(cb, grid[0], grid[1], grid[2]);

    int has_wb = 0;
    for (struct vk_bounce *bn = local_bounces; bn; bn = bn->next) {
        if (bn->writeback) {
            has_wb = 1;
            break;
        }
    }
    if (has_wb) {
        emit_compute_barrier(vc, cb,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_ACCESS_TRANSFER_READ_BIT);
        for (struct vk_bounce *bn = local_bounces; bn; bn = bn->next) {
            if (bn->writeback) {
                VkBufferCopy cp = { 0, bn->src_off, bn->bytes };
                vc->fn.CmdCopyBuffer(cb, bn->tmp_buf, bn->src_buf, 1, &cp);
            }
        }
        emit_compute_barrier(vc, cb,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_ACCESS_SHADER_READ_BIT |
                             VK_ACCESS_SHADER_WRITE_BIT |
                             VK_ACCESS_TRANSFER_READ_BIT);
    }
}

static void splice_bounces(struct vk_bounce **dst_head,
                           struct vk_bounce **src_head)
{
    while (*src_head) {
        struct vk_bounce *b = *src_head;
        *src_head = b->next;
        b->next = *dst_head;
        *dst_head = b;
    }
}

/* ---- Stream descriptor chunk allocator & single kernel launch ----------- */

static int alloc_stream_dset(struct vk_ctx *vc, struct vk_stream_priv *sp,
                             VkDescriptorSetLayout layout,
                             VkDescriptorSet *out_set)
{
    if (sp->cur_chunk) {
        VkDescriptorSetAllocateInfo dsai;
        memset(&dsai, 0, sizeof(dsai));
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = sp->cur_chunk->pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &layout;
        if (vc->fn.AllocateDescriptorSets(vc->dev, &dsai, out_set) == VK_SUCCESS)
            return 0;
        if (sp->cur_chunk->next) {
            sp->cur_chunk = sp->cur_chunk->next;
            dsai.descriptorPool = sp->cur_chunk->pool;
            if (vc->fn.AllocateDescriptorSets(vc->dev, &dsai, out_set) == VK_SUCCESS)
                return 0;
        }
    }

    struct vk_desc_chunk *ch =
        (struct vk_desc_chunk *)calloc(1, sizeof(*ch));
    if (!ch)
        return -1;
    VkDescriptorPoolSize ps = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        KUDA_VK_DESC_CHUNK_SETS * VK_KUDA_MAX_SSBO
    };
    VkDescriptorPoolCreateInfo dpci;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = KUDA_VK_DESC_CHUNK_SETS;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    if (vc->fn.CreateDescriptorPool(vc->dev, &dpci, NULL, &ch->pool) != VK_SUCCESS) {
        free(ch);
        return -1;
    }
    if (!sp->desc_chunks)
        sp->desc_chunks = ch;
    else
        sp->cur_chunk->next = ch;
    sp->cur_chunk = ch;

    VkDescriptorSetAllocateInfo dsai;
    memset(&dsai, 0, sizeof(dsai));
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = ch->pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &layout;
    return vc->fn.AllocateDescriptorSets(vc->dev, &dsai, out_set) == VK_SUCCESS ? 0 : -1;
}

static int stream_ensure_recording(struct vk_ctx *vc, struct vk_stream_priv *sp)
{
    if (sp->submitted) {
        if (vc->fn.WaitForFences(vc->dev, 1, &sp->fence,
                                 VK_TRUE, KUDA_VK_FENCE_TIMEOUT) != VK_SUCCESS)
            return -1;
        vc->fn.ResetCommandBuffer(sp->cmd_buf, 0);
        for (struct vk_desc_chunk *c = sp->desc_chunks; c; c = c->next)
            vc->fn.ResetDescriptorPool(vc->dev, c->pool, 0);
        sp->cur_chunk = sp->desc_chunks;
        free_bounce_list(vc, &sp->bounces);
        sp->submitted = 0;
        sp->pending_ops = 0;
    }
    if (!sp->recording) {
        VkCommandBufferBeginInfo bi;
        memset(&bi, 0, sizeof(bi));
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vc->fn.BeginCommandBuffer(sp->cmd_buf, &bi) != VK_SUCCESS)
            return -1;
        sp->recording = 1;
    }
    return 0;
}

static int stream_submit_recorded(struct vk_ctx *vc, struct vk_stream_priv *sp)
{
    if (!sp->recording)
        return 0;
    if (vc->fn.EndCommandBuffer(sp->cmd_buf) != VK_SUCCESS)
        return -1;
    vc->fn.ResetFences(vc->dev, 1, &sp->fence);
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &sp->cmd_buf;
    if (vc->fn.QueueSubmit(vc->queue, 1, &si, sp->fence) != VK_SUCCESS)
        return -1;
    sp->recording = 0;
    sp->submitted = 1;
    return 0;
}

static CUresult vk_launch(CUcontext ctx, CUfunction f,
                          const struct kuda_launch_cfg *cfg)
{
    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    struct vk_func_priv *fp = resolve_vk_func(f);
    if (!fp)
        return KUDA_ERROR_INVALID_HANDLE;
    if (ensure_func_ready(vc, fp) != 0)
        return KUDA_ERROR_LAUNCH_FAILED;

    VkPipeline pipe = get_or_create_pipeline(vc, fp,
                                             cfg->block[0], cfg->block[1], cfg->block[2]);
    if (!pipe)
        return KUDA_ERROR_LAUNCH_FAILED;

    VkDescriptorBufferInfo buf_infos[VK_KUDA_MAX_SSBO];
    VkWriteDescriptorSet writes[VK_KUDA_MAX_SSBO];
    uint8_t pc_data[VK_KUDA_MAX_PC * 4];
    struct vk_bounce *local_bounces = NULL;
    CUresult br = build_launch_bindings(vc, f->kernel, fp, cfg,
                                        buf_infos, writes, pc_data,
                                        NULL, &local_bounces);
    if (br != KUDA_SUCCESS)
        return br;

    /* Deferred stream batching path */
    if (cfg->stream) {
        struct vk_stream_priv *sp = (struct vk_stream_priv *)cfg->stream->be_priv;
        if (stream_ensure_recording(vc, sp) != 0) {
            free_bounce_list(vc, &local_bounces);
            return KUDA_ERROR_LAUNCH_FAILED;
        }
        VkDescriptorSet dset = VK_NULL_HANDLE;
        if (fp->rec.pointer_count > 0) {
            if (alloc_stream_dset(vc, sp, fp->ds_layout, &dset) != 0) {
                free_bounce_list(vc, &local_bounces);
                return KUDA_ERROR_OUT_OF_MEMORY;
            }
            for (uint32_t b = 0; b < fp->rec.pointer_count; b++)
                writes[b].dstSet = dset;
            vc->fn.UpdateDescriptorSets(vc->dev, fp->rec.pointer_count,
                                        writes, 0, NULL);
        }
        record_dispatch_node(vc, sp->cmd_buf, fp, pipe, dset, pc_data,
                             cfg->grid, local_bounces, sp->pending_ops > 0);
        splice_bounces(&sp->bounces, &local_bounces);
        sp->pending_ops++;
        return KUDA_SUCCESS;
    }

    /* Legacy default stream: synchronize prior stream batches, then submit. */
    CUresult sr = vk_flush_all_streams(ctx);
    if (sr != KUDA_SUCCESS) {
        free_bounce_list(vc, &local_bounces);
        return sr;
    }

    vc->fn.ResetDescriptorPool(vc->dev, vc->imm_desc_pool, 0);
    VkDescriptorSet dset = VK_NULL_HANDLE;
    if (fp->rec.pointer_count > 0) {
        VkDescriptorSetAllocateInfo dsai;
        memset(&dsai, 0, sizeof(dsai));
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = vc->imm_desc_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &fp->ds_layout;
        if (vc->fn.AllocateDescriptorSets(vc->dev, &dsai, &dset) != VK_SUCCESS) {
            free_bounce_list(vc, &local_bounces);
            return KUDA_ERROR_OUT_OF_MEMORY;
        }
        for (uint32_t b = 0; b < fp->rec.pointer_count; b++)
            writes[b].dstSet = dset;
        vc->fn.UpdateDescriptorSets(vc->dev, fp->rec.pointer_count,
                                    writes, 0, NULL);
    }

    vc->fn.ResetCommandBuffer(vc->imm_cb, 0);
    vc->fn.ResetFences(vc->dev, 1, &vc->imm_fence);

    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vc->fn.BeginCommandBuffer(vc->imm_cb, &bi) != VK_SUCCESS) {
        free_bounce_list(vc, &local_bounces);
        return KUDA_ERROR_LAUNCH_FAILED;
    }
    record_dispatch_node(vc, vc->imm_cb, fp, pipe, dset, pc_data,
                         cfg->grid, local_bounces, 0);
    if (vc->fn.EndCommandBuffer(vc->imm_cb) != VK_SUCCESS) {
        free_bounce_list(vc, &local_bounces);
        return KUDA_ERROR_LAUNCH_FAILED;
    }

    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &vc->imm_cb;
    VkResult vr = vc->fn.QueueSubmit(vc->queue, 1, &si, vc->imm_fence);
    if (vr == VK_SUCCESS)
        vr = vc->fn.WaitForFences(vc->dev, 1, &vc->imm_fence,
                                  VK_TRUE, KUDA_VK_FENCE_TIMEOUT);
    free_bounce_list(vc, &local_bounces);
    return vr == VK_SUCCESS ? KUDA_SUCCESS : KUDA_ERROR_LAUNCH_FAILED;
}

/* ---- Stream & Event management ------------------------------------------ */

static CUresult vk_stream_create(CUstream s)
{
    struct vk_ctx *vc = (struct vk_ctx *)s->ctx->be_priv;
    struct vk_stream_priv *sp =
        (struct vk_stream_priv *)calloc(1, sizeof(*sp));
    if (!sp)
        return KUDA_ERROR_OUT_OF_MEMORY;

    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = vc->info->compute_qfam;
    if (vc->fn.CreateCommandPool(vc->dev, &cpci, NULL, &sp->cmd_pool) != VK_SUCCESS) {
        free(sp);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }

    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = sp->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vc->fn.AllocateCommandBuffers(vc->dev, &cbai, &sp->cmd_buf) != VK_SUCCESS) {
        vc->fn.DestroyCommandPool(vc->dev, sp->cmd_pool, NULL);
        free(sp);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }

    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vc->fn.CreateFence(vc->dev, &fci, NULL, &sp->fence) != VK_SUCCESS) {
        vc->fn.DestroyCommandPool(vc->dev, sp->cmd_pool, NULL);
        free(sp);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }

    s->be_priv = sp;
    return KUDA_SUCCESS;
}

static CUresult vk_stream_sync(CUcontext ctx, CUstream s)
{
    if (!s)
        return vk_ctx_sync(ctx);

    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    struct vk_stream_priv *sp = (struct vk_stream_priv *)s->be_priv;
    if (!sp)
        return KUDA_SUCCESS;

    if (sp->recording) {
        if (stream_submit_recorded(vc, sp) != 0)
            return KUDA_ERROR_LAUNCH_FAILED;
    }
    if (sp->submitted) {
        if (vc->fn.WaitForFences(vc->dev, 1, &sp->fence,
                                 VK_TRUE, KUDA_VK_FENCE_TIMEOUT) != VK_SUCCESS)
            return KUDA_ERROR_LAUNCH_FAILED;
        vc->fn.ResetCommandBuffer(sp->cmd_buf, 0);
        for (struct vk_desc_chunk *c = sp->desc_chunks; c; c = c->next)
            vc->fn.ResetDescriptorPool(vc->dev, c->pool, 0);
        sp->cur_chunk = sp->desc_chunks;
        free_bounce_list(vc, &sp->bounces);
        sp->submitted = 0;
        sp->pending_ops = 0;
    }
    return KUDA_SUCCESS;
}

static CUresult vk_stream_query(CUcontext ctx, CUstream s)
{
    if (!s) {
        for (CUstream it = ctx->streams; it; it = it->next) {
            CUresult r = vk_stream_query(ctx, it);
            if (r != KUDA_SUCCESS)
                return r;
        }
        return KUDA_SUCCESS;
    }

    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    struct vk_stream_priv *sp = (struct vk_stream_priv *)s->be_priv;
    if (!sp)
        return KUDA_SUCCESS;

    /* Submit any unsubmitted batch first so spin-waiters on kuStreamQuery
     * make forward progress without deadlocking. */
    if (sp->recording) {
        if (stream_submit_recorded(vc, sp) != 0)
            return KUDA_ERROR_LAUNCH_FAILED;
    }
    if (sp->submitted) {
        VkResult st = vc->fn.GetFenceStatus(vc->dev, sp->fence);
        if (st == VK_NOT_READY)
            return KUDA_ERROR_NOT_READY;
        if (st != VK_SUCCESS)
            return KUDA_ERROR_LAUNCH_FAILED;
        vc->fn.ResetCommandBuffer(sp->cmd_buf, 0);
        for (struct vk_desc_chunk *c = sp->desc_chunks; c; c = c->next)
            vc->fn.ResetDescriptorPool(vc->dev, c->pool, 0);
        sp->cur_chunk = sp->desc_chunks;
        free_bounce_list(vc, &sp->bounces);
        sp->submitted = 0;
        sp->pending_ops = 0;
    }
    return KUDA_SUCCESS;
}

static CUresult vk_stream_destroy(CUstream s)
{
    struct vk_ctx *vc = (struct vk_ctx *)s->ctx->be_priv;
    struct vk_stream_priv *sp = (struct vk_stream_priv *)s->be_priv;
    if (!sp)
        return KUDA_SUCCESS;

    vk_stream_sync(s->ctx, s);
    free_bounce_list(vc, &sp->bounces);
    while (sp->desc_chunks) {
        struct vk_desc_chunk *c = sp->desc_chunks;
        sp->desc_chunks = c->next;
        vc->fn.DestroyDescriptorPool(vc->dev, c->pool, NULL);
        free(c);
    }
    if (sp->fence)
        vc->fn.DestroyFence(vc->dev, sp->fence, NULL);
    if (sp->cmd_pool)
        vc->fn.DestroyCommandPool(vc->dev, sp->cmd_pool, NULL);
    free(sp);
    s->be_priv = NULL;
    return KUDA_SUCCESS;
}

static CUresult vk_event_create(CUevent ev)
{
    struct vk_event_priv *ep =
        (struct vk_event_priv *)calloc(1, sizeof(*ep));
    if (!ep)
        return KUDA_ERROR_OUT_OF_MEMORY;
    ep->ts_slot = UINT32_MAX;
    ev->be_priv = ep;
    return KUDA_SUCCESS;
}

static CUresult vk_event_destroy(CUevent ev)
{
    free(ev->be_priv);
    ev->be_priv = NULL;
    return KUDA_SUCCESS;
}

static CUresult vk_event_record(CUevent ev, CUstream s)
{
    struct vk_ctx *vc = (struct vk_ctx *)ev->ctx->be_priv;
    struct vk_event_priv *ep = (struct vk_event_priv *)ev->be_priv;
    if (!ep)
        return KUDA_ERROR_INVALID_HANDLE;

    int want_timing = ((ev->flags & KU_EVENT_DISABLE_TIMING) == 0);
    ep->has_gpu_ts = 0;
    ep->stream = s;

    if (want_timing && vc->ts_pool) {
        if (ep->ts_slot == UINT32_MAX && vc->ts_next < KUDA_VK_QUERY_CAP)
            ep->ts_slot = vc->ts_next++;

        if (ep->ts_slot < KUDA_VK_QUERY_CAP) {
            if (s) {
                struct vk_stream_priv *sp = (struct vk_stream_priv *)s->be_priv;
                if (stream_ensure_recording(vc, sp) == 0) {
                    vc->fn.CmdResetQueryPool(sp->cmd_buf, vc->ts_pool, ep->ts_slot, 1);
                    vc->fn.CmdWriteTimestamp(sp->cmd_buf,
                                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                             vc->ts_pool, ep->ts_slot);
                    if (stream_submit_recorded(vc, sp) == 0)
                        ep->has_gpu_ts = 1;
                }
            } else {
                CUresult sr = vk_flush_all_streams(ev->ctx);
                if (sr != KUDA_SUCCESS)
                    return sr;
                vc->fn.ResetCommandBuffer(vc->imm_cb, 0);
                vc->fn.ResetFences(vc->dev, 1, &vc->imm_fence);
                VkCommandBufferBeginInfo bi;
                memset(&bi, 0, sizeof(bi));
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                if (vc->fn.BeginCommandBuffer(vc->imm_cb, &bi) == VK_SUCCESS) {
                    vc->fn.CmdResetQueryPool(vc->imm_cb, vc->ts_pool, ep->ts_slot, 1);
                    vc->fn.CmdWriteTimestamp(vc->imm_cb,
                                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                             vc->ts_pool, ep->ts_slot);
                    if (vc->fn.EndCommandBuffer(vc->imm_cb) == VK_SUCCESS) {
                        VkSubmitInfo si;
                        memset(&si, 0, sizeof(si));
                        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                        si.commandBufferCount = 1;
                        si.pCommandBuffers = &vc->imm_cb;
                        if (vc->fn.QueueSubmit(vc->queue, 1, &si, vc->imm_fence) == VK_SUCCESS &&
                            vc->fn.WaitForFences(vc->dev, 1, &vc->imm_fence,
                                                 VK_TRUE, KUDA_VK_FENCE_TIMEOUT) == VK_SUCCESS)
                            ep->has_gpu_ts = 1;
                    }
                }
            }
        }
    }

    if (!ep->has_gpu_ts) {
        CUresult r = vk_stream_sync(ev->ctx, s);
        if (r != KUDA_SUCCESS)
            return r;
    }
    ep->host_ns = monotonic_ns();
    ep->recorded = 1;
    return KUDA_SUCCESS;
}

static int stream_is_live(CUcontext ctx, CUstream target)
{
    if (!target)
        return 0;
    for (CUstream s = ctx->streams; s; s = s->next) {
        if (s == target)
            return 1;
    }
    return 0;
}

static CUresult vk_event_sync(CUevent ev)
{
    struct vk_event_priv *ep = (struct vk_event_priv *)ev->be_priv;
    if (!ep)
        return KUDA_ERROR_INVALID_HANDLE;
    if (!ep->recorded)
        return KUDA_SUCCESS;
    if (ep->stream && stream_is_live(ev->ctx, ep->stream))
        return vk_stream_sync(ev->ctx, ep->stream);
    return vk_ctx_sync(ev->ctx);
}

static CUresult vk_event_query(CUevent ev)
{
    struct vk_event_priv *ep = (struct vk_event_priv *)ev->be_priv;
    if (!ep)
        return KUDA_ERROR_INVALID_HANDLE;
    if (!ep->recorded)
        return KUDA_SUCCESS;
    if (ep->stream && stream_is_live(ev->ctx, ep->stream))
        return vk_stream_query(ev->ctx, ep->stream);
    return KUDA_SUCCESS;
}

static CUresult vk_stream_wait_event(CUcontext ctx, CUstream s,
                                     CUevent ev, unsigned flags)
{
    (void)ctx;
    (void)s;
    (void)flags;
    /* All streams submit onto the single compute VkQueue; ensuring the event's
     * recorded batch is submitted/flushed orders subsequent work after it. */
    return vk_event_sync(ev);
}

static CUresult vk_event_elapsed(CUevent start, CUevent end, float *ms)
{
    struct vk_ctx *vc = (struct vk_ctx *)start->ctx->be_priv;
    struct vk_event_priv *e0 = (struct vk_event_priv *)start->be_priv;
    struct vk_event_priv *e1 = (struct vk_event_priv *)end->be_priv;
    if (!e0 || !e1 || !e0->recorded || !e1->recorded)
        return KUDA_ERROR_INVALID_HANDLE;

    CUresult r = vk_event_sync(start);
    if (r != KUDA_SUCCESS)
        return r;
    r = vk_event_sync(end);
    if (r != KUDA_SUCCESS)
        return r;

    if (e0->has_gpu_ts && e1->has_gpu_ts && vc->ts_pool) {
        uint64_t t0 = 0, t1 = 0;
        VkResult r0 = vc->fn.GetQueryPoolResults(
            vc->dev, vc->ts_pool, e0->ts_slot, 1, sizeof(t0), &t0, sizeof(t0),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        VkResult r1 = vc->fn.GetQueryPoolResults(
            vc->dev, vc->ts_pool, e1->ts_slot, 1, sizeof(t1), &t1, sizeof(t1),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (r0 == VK_SUCCESS && r1 == VK_SUCCESS) {
            uint64_t mask = (vc->info->timestamp_valid_bits >= 64u)
                                ? UINT64_MAX
                                : ((1ULL << vc->info->timestamp_valid_bits) - 1ULL);
            t0 &= mask;
            t1 &= mask;
            if (t1 >= t0) {
                double ns = (double)(t1 - t0) *
                            (double)vc->info->props.limits.timestampPeriod;
                *ms = (float)(ns * 1e-6);
                return KUDA_SUCCESS;
            }
        }
    }

    double diff_ns = (e1->host_ns >= e0->host_ns)
                         ? (double)(e1->host_ns - e0->host_ns)
                         : 0.0;
    *ms = (float)(diff_ns * 1e-6);
    return KUDA_SUCCESS;
}

/* ---- Pre-recorded VkCommandBuffer Graph instantiation & replay ---------- */

static void vk_graph_reset_record(struct vk_ctx *vc,
                                  struct vk_graph_exec_priv *ge)
{
    free_bounce_list(vc, &ge->bounces);
    if (ge->cmd_buf)
        vc->fn.ResetCommandBuffer(ge->cmd_buf, 0);
    if (ge->desc_pool)
        vc->fn.ResetDescriptorPool(vc->dev, ge->desc_pool, 0);
    for (size_t i = 0; i < ge->nnodes; i++)
        ge->nodes[i].dset = VK_NULL_HANDLE;
    ge->recorded = 0;
}

static int vk_graph_ensure_desc_pool(struct vk_ctx *vc,
                                     struct vk_graph_exec_priv *ge,
                                     const struct kuda_launch_cfg *launches,
                                     size_t n)
{
    uint32_t need_sets = 0, need_ssbos = 0;
    for (size_t i = 0; i < n; i++) {
        if (!launches[i].func)
            continue; /* empty topological join node */
        struct vk_func_priv *fp = resolve_vk_func(launches[i].func);
        if (!fp)
            return -1;
        if (fp->rec.pointer_count > 0) {
            need_sets++;
            need_ssbos += fp->rec.pointer_count;
        }
    }
    if (need_sets == 0)
        return 0;
    if (ge->desc_pool && ge->desc_cap >= need_ssbos)
        return 0;

    if (ge->desc_pool) {
        vc->fn.DestroyDescriptorPool(vc->dev, ge->desc_pool, NULL);
        ge->desc_pool = VK_NULL_HANDLE;
        ge->desc_cap = 0;
    }

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, need_ssbos };
    VkDescriptorPoolCreateInfo dpci;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = (uint32_t)n;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    if (vc->fn.CreateDescriptorPool(vc->dev, &dpci, NULL, &ge->desc_pool) != VK_SUCCESS)
        return -1;
    ge->desc_cap = need_ssbos;
    return 0;
}

static CUresult vk_graph_record(struct vk_ctx *vc,
                                struct vk_graph_exec_priv *ge,
                                const struct kuda_launch_cfg *launches,
                                size_t n)
{
    vk_graph_reset_record(vc, ge);
    if (n == 0) {
        ge->recorded = 1;
        return KUDA_SUCCESS;
    }
    if (vk_graph_ensure_desc_pool(vc, ge, launches, n) != 0)
        return KUDA_ERROR_OUT_OF_MEMORY;

    /* Reusable primary command buffer (flags = 0: repeatable submission). */
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = 0;
    if (vc->fn.BeginCommandBuffer(ge->cmd_buf, &bi) != VK_SUCCESS)
        return KUDA_ERROR_LAUNCH_FAILED;

    size_t dispatched = 0;
    for (size_t i = 0; i < n; i++) {
        const struct kuda_launch_cfg *cfg = &launches[i];
        struct vk_graph_node_snap *sn = &ge->nodes[i];
        if (!cfg->func) {
            sn->func = NULL;
            sn->params_size = 0;
            sn->dset = VK_NULL_HANDLE;
            continue;
        }
        struct vk_func_priv *fp = resolve_vk_func(cfg->func);
        if (!fp || ensure_func_ready(vc, fp) != 0) {
            vc->fn.EndCommandBuffer(ge->cmd_buf);
            vk_graph_reset_record(vc, ge);
            return KUDA_ERROR_LAUNCH_FAILED;
        }
        VkPipeline pipe = get_or_create_pipeline(
            vc, fp, cfg->block[0], cfg->block[1], cfg->block[2]);
        if (!pipe) {
            vc->fn.EndCommandBuffer(ge->cmd_buf);
            vk_graph_reset_record(vc, ge);
            return KUDA_ERROR_LAUNCH_FAILED;
        }

        VkDescriptorBufferInfo buf_infos[VK_KUDA_MAX_SSBO];
        VkWriteDescriptorSet writes[VK_KUDA_MAX_SSBO];
        uint8_t pc_data[VK_KUDA_MAX_PC * 4];
        struct vk_bounce *local_bounces = NULL;
        memset(sn->bound_gen, 0, sizeof(sn->bound_gen));
        CUresult br = build_launch_bindings(vc, cfg->func->kernel, fp, cfg,
                                            buf_infos, writes, pc_data,
                                            sn->bound_gen, &local_bounces);
        if (br != KUDA_SUCCESS) {
            vc->fn.EndCommandBuffer(ge->cmd_buf);
            vk_graph_reset_record(vc, ge);
            return br;
        }

        VkDescriptorSet dset = VK_NULL_HANDLE;
        if (fp->rec.pointer_count > 0) {
            VkDescriptorSetAllocateInfo dsai;
            memset(&dsai, 0, sizeof(dsai));
            dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool = ge->desc_pool;
            dsai.descriptorSetCount = 1;
            dsai.pSetLayouts = &fp->ds_layout;
            if (vc->fn.AllocateDescriptorSets(vc->dev, &dsai, &dset) != VK_SUCCESS) {
                free_bounce_list(vc, &local_bounces);
                vc->fn.EndCommandBuffer(ge->cmd_buf);
                vk_graph_reset_record(vc, ge);
                return KUDA_ERROR_OUT_OF_MEMORY;
            }
            for (uint32_t b = 0; b < fp->rec.pointer_count; b++)
                writes[b].dstSet = dset;
            vc->fn.UpdateDescriptorSets(vc->dev, fp->rec.pointer_count,
                                        writes, 0, NULL);
        }

        record_dispatch_node(vc, ge->cmd_buf, fp, pipe, dset, pc_data,
                             cfg->grid, local_bounces, dispatched > 0);
        splice_bounces(&ge->bounces, &local_bounces);
        dispatched++;

        uint16_t psize = (uint16_t)cfg->params_size;
        if (psize > sn->params_size) {
            uint8_t *nb = (uint8_t *)realloc(sn->params_copy, psize);
            if (!nb) {
                vc->fn.EndCommandBuffer(ge->cmd_buf);
                vk_graph_reset_record(vc, ge);
                return KUDA_ERROR_OUT_OF_MEMORY;
            }
            sn->params_copy = nb;
        }
        sn->func = cfg->func;
        for (int d = 0; d < 3; d++) {
            sn->grid[d]  = cfg->grid[d];
            sn->block[d] = cfg->block[d];
        }
        sn->smem = cfg->smem;
        sn->params_size = psize;
        if (psize && cfg->params)
            memcpy(sn->params_copy, cfg->params, psize);
        sn->dset = dset;
    }

    if (vc->fn.EndCommandBuffer(ge->cmd_buf) != VK_SUCCESS) {
        vk_graph_reset_record(vc, ge);
        return KUDA_ERROR_LAUNCH_FAILED;
    }
    ge->recorded = 1;
    return KUDA_SUCCESS;
}

static int vk_graph_matches(struct vk_ctx *vc,
                            const struct vk_graph_exec_priv *ge,
                            const struct kuda_launch_cfg *launches,
                            size_t n)
{
    if (!ge->recorded || ge->nnodes != n)
        return 0;
    /* Any unaligned bounce buffer requires a fresh pre-dispatch copy of the
     * latest source buffer contents unless all inputs remained unchanged;
     * re-recording only when bounces exist keeps aligned graphs zero-overhead. */
    if (ge->bounces != NULL)
        return 0;

    for (size_t i = 0; i < n; i++) {
        const struct kuda_launch_cfg *cfg = &launches[i];
        const struct vk_graph_node_snap *sn = &ge->nodes[i];
        if (!cfg->func) {
            if (sn->func != NULL)
                return 0;
            continue;
        }
        if (cfg->func != sn->func ||
            cfg->grid[0] != sn->grid[0] || cfg->grid[1] != sn->grid[1] ||
            cfg->grid[2] != sn->grid[2] || cfg->block[0] != sn->block[0] ||
            cfg->block[1] != sn->block[1] || cfg->block[2] != sn->block[2] ||
            cfg->params_size != sn->params_size)
            return 0;
        if (sn->params_size > 0) {
            if (!cfg->params ||
                memcmp(cfg->params, sn->params_copy, sn->params_size) != 0)
                return 0;
        }
        const struct vk_func_priv *fp = resolve_vk_func(cfg->func);
        if (!fp)
            return 0;
        const struct kuda_kernel_info *ki = cfg->func->kernel;
        const uint8_t *win = (const uint8_t *)cfg->params;
        for (uint32_t b = 0; b < fp->rec.pointer_count; b++) {
            uint16_t ord = fp->rec.pointer_ordinals[b];
            CUdeviceptr ptr = 0;
            if (win && ord < ki->nparams &&
                ki->params[ord].size == sizeof(CUdeviceptr))
                memcpy(&ptr, win + ki->params[ord].offset, sizeof(ptr));
            if (ptr == 0) {
                if (sn->bound_gen[b] != 0)
                    return 0;
            } else {
                struct vk_alloc *a = find_alloc(vc, ptr, NULL, NULL);
                if (!a || a->gen != sn->bound_gen[b])
                    return 0;
            }
        }
    }
    return 1;
}

static void vk_graph_free_priv(struct vk_ctx *vc,
                               struct vk_graph_exec_priv *ge)
{
    if (!ge)
        return;
    if (vc && vc->dev) {
        free_bounce_list(vc, &ge->bounces);
        if (ge->fence)
            vc->fn.DestroyFence(vc->dev, ge->fence, NULL);
        if (ge->desc_pool)
            vc->fn.DestroyDescriptorPool(vc->dev, ge->desc_pool, NULL);
        if (ge->cmd_pool)
            vc->fn.DestroyCommandPool(vc->dev, ge->cmd_pool, NULL);
    }
    if (ge->nodes) {
        for (size_t i = 0; i < ge->nnodes; i++)
            free(ge->nodes[i].params_copy);
        free(ge->nodes);
    }
    free(ge);
}

static CUresult vk_graph_instantiate(CUcontext ctx, CUgraphExec exec,
                                     const struct kuda_launch_cfg *launches,
                                     size_t n)
{
    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    struct vk_graph_exec_priv *ge =
        (struct vk_graph_exec_priv *)calloc(1, sizeof(*ge));
    if (!ge)
        return KUDA_ERROR_OUT_OF_MEMORY;

    ge->nnodes = n;
    if (n > 0) {
        ge->nodes = (struct vk_graph_node_snap *)calloc(n, sizeof(*ge->nodes));
        if (!ge->nodes) {
            free(ge);
            return KUDA_ERROR_OUT_OF_MEMORY;
        }

        VkCommandPoolCreateInfo cpci;
        memset(&cpci, 0, sizeof(cpci));
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = vc->info->compute_qfam;
        if (vc->fn.CreateCommandPool(vc->dev, &cpci, NULL, &ge->cmd_pool) != VK_SUCCESS) {
            vk_graph_free_priv(vc, ge);
            return KUDA_ERROR_OUT_OF_MEMORY;
        }

        VkCommandBufferAllocateInfo cbai;
        memset(&cbai, 0, sizeof(cbai));
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = ge->cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vc->fn.AllocateCommandBuffers(vc->dev, &cbai, &ge->cmd_buf) != VK_SUCCESS) {
            vk_graph_free_priv(vc, ge);
            return KUDA_ERROR_OUT_OF_MEMORY;
        }

        VkFenceCreateInfo fci;
        memset(&fci, 0, sizeof(fci));
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vc->fn.CreateFence(vc->dev, &fci, NULL, &ge->fence) != VK_SUCCESS) {
            vk_graph_free_priv(vc, ge);
            return KUDA_ERROR_OUT_OF_MEMORY;
        }

        /* Pre-record the full DAG now when all device buffers are already
         * allocated (the standard path).  If a template graph carries
         * placeholder addresses to be filled via kuGraphKernelNodeSetParams
         * before first launch, defer recording to vk_graph_exec. */
        CUresult rr = vk_graph_record(vc, ge, launches, n);
        if (rr != KUDA_SUCCESS && rr != KUDA_ERROR_INVALID_VALUE) {
            vk_graph_free_priv(vc, ge);
            return rr;
        }
    } else {
        ge->recorded = 1;
    }

    exec->be_priv = ge;
    return KUDA_SUCCESS;
}

static CUresult vk_graph_exec(CUcontext ctx, CUgraphExec exec,
                              const struct kuda_launch_cfg *launches,
                              size_t n)
{
    struct vk_ctx *vc = (struct vk_ctx *)ctx->be_priv;
    struct vk_graph_exec_priv *ge = (struct vk_graph_exec_priv *)exec->be_priv;
    if (!ge)
        return KUDA_ERROR_INVALID_HANDLE;
    if (n == 0)
        return KUDA_SUCCESS;

    CUstream target_stream = launches[0].stream;
    CUresult sr = target_stream ? vk_stream_sync(ctx, target_stream)
                                : vk_flush_all_streams(ctx);
    if (sr != KUDA_SUCCESS)
        return sr;

    if (!vk_graph_matches(vc, ge, launches, n)) {
        CUresult rr = vk_graph_record(vc, ge, launches, n);
        if (rr != KUDA_SUCCESS)
            return rr;
    }

    vc->fn.ResetFences(vc->dev, 1, &ge->fence);
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ge->cmd_buf;
    VkResult vr = vc->fn.QueueSubmit(vc->queue, 1, &si, ge->fence);
    if (vr == VK_SUCCESS)
        vr = vc->fn.WaitForFences(vc->dev, 1, &ge->fence,
                                  VK_TRUE, KUDA_VK_FENCE_TIMEOUT);
    return vr == VK_SUCCESS ? KUDA_SUCCESS : KUDA_ERROR_LAUNCH_FAILED;
}

static void vk_graph_exec_destroy(CUcontext ctx, CUgraphExec exec)
{
    struct vk_ctx *vc = ctx ? (struct vk_ctx *)ctx->be_priv : NULL;
    struct vk_graph_exec_priv *ge = (struct vk_graph_exec_priv *)exec->be_priv;
    exec->be_priv = NULL;
    vk_graph_free_priv(vc, ge);
}

/* ---- Backend vtable export ---------------------------------------------- */

static const struct kuda_backend kuda_vk_be = {
    .name              = "vulkan",
    .image_arch        = (int)KFATBIN_ARCH_VK,
    .probe             = vk_probe,
    .device_name       = vk_device_name,
    .device_attr       = vk_device_attr,
    .device_total_mem  = vk_device_total_mem,
    .ctx_create        = vk_ctx_create,
    .ctx_destroy       = vk_ctx_destroy,
    .ctx_sync          = vk_ctx_sync,
    .module_load_image = vk_module_load_image,
    .module_load       = vk_module_load,
    .module_unload     = vk_module_unload,
    .mem_alloc         = vk_mem_alloc,
    .mem_free          = vk_mem_free,
    .mem_info          = vk_mem_info,
    .memcpy_h2d        = vk_memcpy_h2d,
    .memcpy_d2h        = vk_memcpy_d2h,
    .memcpy_d2d        = vk_memcpy_d2d,
    .memset_d8         = vk_memset_d8,
    .memset_d32        = vk_memset_d32,
    .launch            = vk_launch,
    .stream_create     = vk_stream_create,
    .stream_destroy    = vk_stream_destroy,
    .stream_sync       = vk_stream_sync,
    .stream_query      = vk_stream_query,
    .stream_wait_event = vk_stream_wait_event,
    .event_create      = vk_event_create,
    .event_destroy     = vk_event_destroy,
    .event_record      = vk_event_record,
    .event_sync        = vk_event_sync,
    .event_query       = vk_event_query,
    .event_elapsed     = vk_event_elapsed,
    .graph_instantiate  = vk_graph_instantiate,
    .graph_exec         = vk_graph_exec,
    .graph_exec_destroy = vk_graph_exec_destroy,
};

const struct kuda_backend *kuda_backend_vk(void)
{
    return &kuda_vk_be;
}

const struct kuda_backend *kuda_backend_bsp(void)
{
    return &kuda_vk_be;
}

#else
typedef int kuda_backend_vk_unused;
#endif /* KUDA_VK */
