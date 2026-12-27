/*
 * bsp_default.c - weak BSP fallbacks for a core-only link.
 *
 * With no libkudabsp.a linked, kuInit falls back to the CPU sim backend on a
 * generic device model and no built-in operators (sim descriptor modules
 * still work).  A machine BSP overrides all four symbols; see internal.h for
 * the archive link order / -u contract that makes the strong definitions win.
 */
#include "internal.h"
#include "cubin.h"
#include <kuda_sim.h>
#include <stdlib.h>
#include <string.h>

#ifndef KUDA_VK
__attribute__((weak)) const struct kuda_backend *kuda_backend_bsp(void)
{
    return NULL;
}
#endif

__attribute__((weak)) CUresult kuda_sim_device_attr(CUdevice_attribute attrib,
                                                    int *pi)
{
    switch (attrib) {
    case KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:          *pi = 1024; break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:                *pi = 1024; break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:                *pi = 1024; break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z:                *pi = 64; break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:                 *pi = 0x7fffffff; break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:                 *pi = 65535; break;
    case KU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z:                 *pi = 65535; break;
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK:    *pi = 48 * 1024; break;
    case KU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY:          *pi = 64 * 1024; break;
    case KU_DEVICE_ATTRIBUTE_WARP_SIZE:                      *pi = 32; break;
    case KU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK:        *pi = 65536; break;
    case KU_DEVICE_ATTRIBUTE_CLOCK_RATE:                     *pi = 0; break;
    case KU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:           *pi = 1; break;
    case KU_DEVICE_ATTRIBUTE_INTEGRATED:                     *pi = 1; break;
    case KU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY:            *pi = 1; break;
    case KU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS:             *pi = 0; break;
    case KU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE:              *pi = 0; break;
    case KU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH:        *pi = 0; break;
    case KU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE:                  *pi = 0; break;
    case KU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: *pi = 1024; break;
    case KU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT:             *pi = 0; break;
    case KU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING:             *pi = 1; break;
    case KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:       *pi = 0; break;
    case KU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:       *pi = 0; break;
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR:
        *pi = 48 * 1024;
        break;
    case KU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: *pi = 65536; break;
    case KU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH:             *pi = 0; break;
    case KU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN:
        *pi = 48 * 1024;
        break;
    case KU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR:  *pi = 16; break;
    case KU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK: *pi = 0; break;
    default:
        return KUDA_ERROR_INVALID_VALUE;
    }
    return KUDA_SUCCESS;
}

__attribute__((weak)) int kuda_sim_arch_ok(int arch)
{
    (void)arch;
    return 1;
}

/* Core-only fallback for binary images: parse an NVIDIA cubin into the
 * format-neutral kernel table with the machine-independent parser.  Nothing is
 * uploaded and no CPU twin is registered, so metadata queries and
 * kuModuleGetFunction work while a launch still resolves through the (empty)
 * ops registry and reports NOT_FOUND.  A BSP overrides this to load its own
 * image format and to gate the accepted archs. */
__attribute__((weak)) CUresult kuda_sim_module_load_image(CUmodule mod,
                                                          const void *image,
                                                          size_t size_hint)
{
    size_t size = cubin_image_size(image, size_hint);
    if (size == 0)
        return KUDA_ERROR_INVALID_IMAGE;
    uint8_t *copy = (uint8_t *)malloc(size);
    if (!copy)
        return KUDA_ERROR_OUT_OF_MEMORY;
    memcpy(copy, image, size);

    /* ~80KB of kernel descriptors: heap, not the caller's stack. */
    struct cubin_image *img = (struct cubin_image *)calloc(1, sizeof(*img));
    if (!img) {
        free(copy);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }
    img->data = copy;
    img->size = size;
    int prc = cubin_parse(img, copy, size);
    if (prc != KUBIN_OK || img->nkernels < 0 ||
        img->nkernels > KUDA_MAX_KERNELS) {
        free(img);
        free(copy);
        return KUDA_ERROR_INVALID_IMAGE;
    }

    mod->image_copy = copy;
    mod->image_size = size;
    mod->arch = img->sm;
    mod->nkernels = img->nkernels;
    for (int i = 0; i < img->nkernels; i++) {
        const struct cubin_kernel *k = &img->kernels[i];
        struct kuda_kernel_info *ki = &mod->kernels[i];
        strncpy(ki->name, k->name, KUDA_NAME_MAX - 1);
        ki->name[KUDA_NAME_MAX - 1] = '\0';
        ki->nparams = k->nparams;
        for (unsigned p = 0; p < k->nparams; p++) {
            ki->params[p].ordinal = k->params[p].ordinal;
            ki->params[p].offset = k->params[p].offset;
            ki->params[p].size = k->params[p].size;
        }
        ki->param_base = k->param_base;
        ki->param_total = k->param_total;
        ki->shared_size = k->shared_size;
        ki->frame_size = k->frame_size;
        ki->reg_count = k->reg_count;
        ki->cbank0_size = k->cbank[0].size;
    }
    free(img);
    return KUDA_SUCCESS;
}

static const struct kuda_sim_kernel no_kernels[1];
__attribute__((weak)) const struct kuda_sim_module kuda_sim_module_ops = {
    KUDA_SIM_MODULE_MAGIC, 0, no_kernels
};