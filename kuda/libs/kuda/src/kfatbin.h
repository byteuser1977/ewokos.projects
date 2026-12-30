/*
 * kfatbin.h - KUDA multi-arch fatbin container (kudacc output).
 *
 * One container holds one binary image per target arch, so a single .kfatbin
 * artifact loads on every KUDA backend: the core picks the entry matching the
 * active backend's image_arch and hands the payload to module_load_image.
 * Owned by libkuda (machine-independent, like fatbin.h); the kudacc packer
 * (projects/kudacc) includes this same header.
 *
 * Layout (all little-endian, payloads 8-byte aligned):
 *   header: u32 magic 'KFAT', u16 version, u16 entry_count, u32 total_bytes
 *   entry:  u32 arch (87 = sm_87 cubin, 690 = Adreno image,
 *                   71 = V3D 7.1 v3d image, 900 = RV64 rvk image,
 *                   1100 = Apple M4 m4k image),
 *           u32 kind, u32 offset (from image start), u32 size,
 *           u32 flags (0 in v1), u32 reserved
 *   payloads tile the rest of the container in entry order.
 *
 * v1 stores uncompressed payloads only (mirrors the fatbin loader's
 * uncompressed-cubin limitation).
 */
#ifndef KUDA_KFATBIN_H
#define KUDA_KFATBIN_H

#include <stddef.h>
#include <stdint.h>

#define KFATBIN_MAGIC   0x5441464Bu /* "KFAT" */
#define KFATBIN_VERSION 1u

#define KFATBIN_KIND_CUBIN 1u /* NVIDIA cubin (KUDA ELF), arch = SM */
#define KFATBIN_KIND_Q8B   2u /* q8b_kuda image, arch = Q8B_KUDA_ARCH */
#define KFATBIN_KIND_RV64  3u /* RISC-V RV64+RVV PIC image (.rvk), arch = KUDA_ARCH_RV64 */
#define KFATBIN_KIND_V3D   4u /* v3d_kuda image, arch = V3D_KUDA_ARCH */
#define KFATBIN_KIND_VK    5u /* Vulkan SPIR-V kvk image, arch = KFATBIN_ARCH_VK */
#define KFATBIN_KIND_M4    6u /* Apple9 m4_kuda image (.m4k), arch = KFATBIN_ARCH_M4 */

#define KUDA_ARCH_RV64     900u
#define KFATBIN_ARCH_VK    1000u
#define KFATBIN_ARCH_M4    1100u

#define KFATBIN_OK            0
#define KFATBIN_ERR_IMAGE     (-1) /* malformed container / truncated entry */
#define KFATBIN_ERR_NO_BINARY (-2) /* no entry for the requested arch */

struct kfatbin_header {
    uint32_t magic;
    uint16_t version;
    uint16_t entry_count;
    uint32_t total_bytes;   /* header + entries + payloads */
};

struct kfatbin_entry {
    uint32_t arch;
    uint32_t kind;
    uint32_t offset;        /* payload origin, from image start */
    uint32_t size;          /* payload bytes */
    uint32_t flags;
    uint32_t reserved;
};

/* 1 if the buffer starts with a plausible kfatbin header. */
int kfatbin_probe(const void *image, size_t size);

/* Total container extent from the header itself, or 0 when malformed. */
size_t kfatbin_image_size(const void *image);

/* Number of entries (header value; 0 when not a kfatbin). */
unsigned kfatbin_entry_count(const void *image);

/* Select the payload for target_arch (exact match).  *out points into
 * image.  Returns KFATBIN_OK / KFATBIN_ERR_IMAGE / KFATBIN_ERR_NO_BINARY. */
int kfatbin_select(const void *image, size_t size, int target_arch,
                   const uint8_t **out, size_t *out_size);

#endif /* KUDA_KFATBIN_H */