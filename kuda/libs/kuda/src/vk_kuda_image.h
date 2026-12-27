/*
 * vk_kuda_image.h - Self-contained portable Vulkan 1.1 SPIR-V kernel container
 * ("KVK1") emitted by kudacc-vk and consumed by libkuda / Vulkan BSP loaders.
 *
 * Shared between:
 *   - projects/kudacc (kudacc-vk backend packer & verify_vk validator)
 *   - projects/kuda/libs/kuda/src/vk_kuda_image.c (freestanding KVK1 parser)
 *   - machine Vulkan BSP loaders consuming KFATBIN_KIND_VK payloads
 *
 * Wire layout (little-endian, SPIR-V payloads 4-byte aligned, no implicit
 * struct padding):
 *   [0 .. 32)                                  struct vk_kuda_header
 *   [32 .. 32 + kernel_count * 1096)           struct vk_kuda_kernel[kernel_count]
 *   [payload_base .. total_bytes)              SPIR-V modules (spv_offset relative
 *                                              to payload_base)
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef KUDA_VK_KUDA_IMAGE_H
#define KUDA_VK_KUDA_IMAGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VK_KUDA_MAGIC          0x314B564Bu /* "KVK1" little-endian */
#define VK_KUDA_SPV_MAGIC      0x07230203u /* SPIR-V magic word */
#define VK_KUDA_VERSION        1u
#define VK_KUDA_NAME_MAX       128u
#define VK_KUDA_MAX_PARAMS     32u
#define VK_KUDA_MAX_SSBO       16u
#define VK_KUDA_MAX_PC         32u         /* max 4-byte push-constant slots (128B) */
#define VK_KUDA_MAX_KERNELS    128u
#define VK_KUDA_MAX_BYTES      (64u << 20) /* 64 MiB defensive upper bound */

/* Argument kind & element metadata (wire-identical to kmeta_param) */
#define VK_KUDA_ARG_POINTER    0u
#define VK_KUDA_ARG_SCALAR     1u

#define VK_KUDA_PARAM_ROWS     1u
#define VK_KUDA_PARAM_READONLY 2u

#define VK_KUDA_ELEM_FLOAT     0u
#define VK_KUDA_ELEM_INT       1u
#define VK_KUDA_ELEM_UINT      2u
#define VK_KUDA_ELEM_UINT8     3u
#define VK_KUDA_ELEM_UINT16    4u
#define VK_KUDA_ELEM_FLOAT4    5u

/* Push-constant slot kinds */
#define VK_KUDA_PC_SCALAR      0u /* scalar CUDA param at param_ordinal */
#define VK_KUDA_PC_GDIM_X      1u
#define VK_KUDA_PC_GDIM_Y      2u
#define VK_KUDA_PC_GDIM_Z      3u
#define VK_KUDA_PC_BDIM_X      4u
#define VK_KUDA_PC_BDIM_Y      5u
#define VK_KUDA_PC_BDIM_Z      6u
#define VK_KUDA_PC_NULL_MASK   7u

/* Parser status codes (mirror kfatbin.h) */
#define VK_KUDA_OK             0
#define VK_KUDA_ERR_IMAGE      (-1)
#define VK_KUDA_ERR_NOT_FOUND  (-2)

struct vk_kuda_param {
    uint16_t ordinal;       /* declaration order == param window order */
    uint16_t kind;          /* VK_KUDA_ARG_POINTER / VK_KUDA_ARG_SCALAR */
    uint16_t size;          /* bytes in param window (8 pointer, 4 scalar) */
    uint16_t offset;        /* byte offset within the param window */
    uint16_t elem_size;     /* pointee element bytes (1/2/4/16); 0 for scalar */
    uint16_t elem_base;     /* VK_KUDA_ELEM_* */
    uint16_t flags;         /* VK_KUDA_PARAM_* */
    uint16_t binding;       /* SSBO binding for pointers; 0xffff for scalars */
    uint16_t uniform_dword; /* 0xffff init */
    uint16_t reserved;
};

struct vk_kuda_pc_field {
    uint16_t kind;          /* VK_KUDA_PC_* */
    uint16_t param_ordinal; /* valid when kind == VK_KUDA_PC_SCALAR */
    uint16_t offset;        /* byte offset in push-constant block */
    uint16_t size;          /* byte size (always 4) */
};

struct vk_kuda_kernel {
    char     name[VK_KUDA_NAME_MAX];
    uint32_t local_size[3];
    uint32_t shared_size;
    uint32_t spv_offset;    /* byte offset from payload start */
    uint32_t spv_bytes;     /* SPIR-V byte length (multiple of 4) */
    uint16_t nparams;
    uint16_t pointer_count;
    uint16_t scalar_count;
    uint16_t pc_count;      /* number of active pc_fields */
    uint32_t pc_bytes;      /* push-constant block size in bytes */
    uint16_t uses_shuffle;
    uint16_t reserved;
    uint16_t pointer_ordinals[VK_KUDA_MAX_SSBO];
    struct vk_kuda_param    params[VK_KUDA_MAX_PARAMS];
    struct vk_kuda_pc_field pc_fields[VK_KUDA_MAX_PC];
};

struct vk_kuda_header {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t kernel_count;
    uint32_t total_bytes;
    uint32_t reserved[3];
};

/* Return 1 if image begins with a valid KVK1 magic and version, else 0. */
int    vk_kuda_probe(const void *image, size_t size);

/* Return total_bytes from a probed header if structurally in-range, else 0. */
size_t vk_kuda_image_size(const void *image, size_t size);

/* Fully validate a KVK1 container: header, every kernel record, parameter
 * metadata, push-constant layout (<= 128B Vulkan 1.1 minimum), unique kernel
 * names, and every embedded SPIR-V module's bounds, alignment and magic word.
 * Optionally populates *out_hdr. Returns VK_KUDA_OK or VK_KUDA_ERR_IMAGE. */
int    vk_kuda_validate(const void *image, size_t size,
                        struct vk_kuda_header *out_hdr);

/* Decode kernel record at `index` and return a direct pointer to its embedded
 * SPIR-V bytes inside `image`.  Validates header and target record bounds. */
int    vk_kuda_get_kernel(const void *image, size_t size, uint32_t index,
                          struct vk_kuda_kernel *out_rec,
                          const uint8_t **out_spv, size_t *out_spv_bytes);

/* Look up kernel by exact name in a KVK1 container. Returns VK_KUDA_OK,
 * VK_KUDA_ERR_NOT_FOUND, or VK_KUDA_ERR_IMAGE. */
int    vk_kuda_find_kernel(const void *image, size_t size, const char *name,
                           struct vk_kuda_kernel *out_rec,
                           const uint8_t **out_spv, size_t *out_spv_bytes);

#ifdef __cplusplus
}
#endif

#endif /* KUDA_VK_KUDA_IMAGE_H */
