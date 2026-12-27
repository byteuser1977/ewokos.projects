/*
 * vk_kuda_image.c - Freestanding byte-wise validator and kernel lookup parser
 * for KVK1 portable Vulkan 1.1 SPIR-V kernel containers.
 *
 * Mirrors kfatbin.c: uses explicit little-endian byte reads with zero heap
 * allocation, zero stdio, and zero Vulkan/device dependencies so any KUDA BSP
 * or host tool can parse KFATBIN_KIND_VK payloads safely regardless of buffer
 * alignment.
 *
 * SPDX-License-Identifier: MIT
 */
#include "vk_kuda_image.h"
#include <string.h>

#define KVK_HDR_BYTES     32u
#define KVK_PARAM_BYTES   20u
#define KVK_PC_BYTES      8u
#define KVK_KERNEL_BYTES  1096u

typedef char vk_kuda_hdr_sz_ok[(sizeof(struct vk_kuda_header) == KVK_HDR_BYTES) ? 1 : -1];
typedef char vk_kuda_param_sz_ok[(sizeof(struct vk_kuda_param) == KVK_PARAM_BYTES) ? 1 : -1];
typedef char vk_kuda_pc_sz_ok[(sizeof(struct vk_kuda_pc_field) == KVK_PC_BYTES) ? 1 : -1];
typedef char vk_kuda_kern_sz_ok[(sizeof(struct vk_kuda_kernel) == KVK_KERNEL_BYTES) ? 1 : -1];

static uint16_t rd16(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t rd32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static void decode_header(const uint8_t *p, struct vk_kuda_header *h)
{
    h->magic        = rd32(p + 0);
    h->version      = rd32(p + 4);
    h->header_bytes = rd32(p + 8);
    h->kernel_count = rd32(p + 12);
    h->total_bytes  = rd32(p + 16);
    h->reserved[0]  = rd32(p + 20);
    h->reserved[1]  = rd32(p + 24);
    h->reserved[2]  = rd32(p + 28);
}

static void decode_kernel(const uint8_t *p, struct vk_kuda_kernel *k)
{
    uint32_t i;
    memcpy(k->name, p, VK_KUDA_NAME_MAX);
    k->local_size[0] = rd32(p + 128);
    k->local_size[1] = rd32(p + 132);
    k->local_size[2] = rd32(p + 136);
    k->shared_size   = rd32(p + 140);
    k->spv_offset    = rd32(p + 144);
    k->spv_bytes     = rd32(p + 148);
    k->nparams       = rd16(p + 152);
    k->pointer_count = rd16(p + 154);
    k->scalar_count  = rd16(p + 156);
    k->pc_count      = rd16(p + 158);
    k->pc_bytes      = rd32(p + 160);
    k->uses_shuffle  = rd16(p + 164);
    k->reserved      = rd16(p + 166);
    for (i = 0; i < VK_KUDA_MAX_SSBO; i++) {
        k->pointer_ordinals[i] = rd16(p + 168 + i * 2u);
    }
    for (i = 0; i < VK_KUDA_MAX_PARAMS; i++) {
        const uint8_t *q = p + 200 + i * KVK_PARAM_BYTES;
        k->params[i].ordinal       = rd16(q + 0);
        k->params[i].kind          = rd16(q + 2);
        k->params[i].size          = rd16(q + 4);
        k->params[i].offset        = rd16(q + 6);
        k->params[i].elem_size     = rd16(q + 8);
        k->params[i].elem_base     = rd16(q + 10);
        k->params[i].flags         = rd16(q + 12);
        k->params[i].binding       = rd16(q + 14);
        k->params[i].uniform_dword = rd16(q + 16);
        k->params[i].reserved      = rd16(q + 18);
    }
    for (i = 0; i < VK_KUDA_MAX_PC; i++) {
        const uint8_t *q = p + 840 + i * KVK_PC_BYTES;
        k->pc_fields[i].kind          = rd16(q + 0);
        k->pc_fields[i].param_ordinal = rd16(q + 2);
        k->pc_fields[i].offset        = rd16(q + 4);
        k->pc_fields[i].size          = rd16(q + 6);
    }
}

static int parse_header_checked(const uint8_t *p, size_t size,
                                struct vk_kuda_header *hdr,
                                size_t *out_payload_base,
                                size_t *out_payload_size)
{
    size_t rec_bytes;
    if (!p || size < KVK_HDR_BYTES)
        return VK_KUDA_ERR_IMAGE;
    decode_header(p, hdr);
    if (hdr->magic != VK_KUDA_MAGIC || hdr->version != VK_KUDA_VERSION)
        return VK_KUDA_ERR_IMAGE;
    if (hdr->header_bytes != KVK_HDR_BYTES)
        return VK_KUDA_ERR_IMAGE;
    if (hdr->kernel_count == 0u || hdr->kernel_count > VK_KUDA_MAX_KERNELS)
        return VK_KUDA_ERR_IMAGE;
    if (hdr->total_bytes < KVK_HDR_BYTES ||
        hdr->total_bytes > VK_KUDA_MAX_BYTES ||
        (size_t)hdr->total_bytes > size)
        return VK_KUDA_ERR_IMAGE;
    rec_bytes = (size_t)hdr->kernel_count * KVK_KERNEL_BYTES;
    if (rec_bytes > (size_t)hdr->total_bytes - KVK_HDR_BYTES)
        return VK_KUDA_ERR_IMAGE;
    *out_payload_base = KVK_HDR_BYTES + rec_bytes;
    *out_payload_size = (size_t)hdr->total_bytes - *out_payload_base;
    return VK_KUDA_OK;
}

static int validate_record(const struct vk_kuda_kernel *rec,
                           const uint8_t *payload, size_t payload_size)
{
    uint32_t i;
    if (rec->name[0] == '\0' || rec->name[VK_KUDA_NAME_MAX - 1u] != '\0')
        return VK_KUDA_ERR_IMAGE;
    if (rec->nparams == 0u || rec->nparams > VK_KUDA_MAX_PARAMS)
        return VK_KUDA_ERR_IMAGE;
    if (rec->pointer_count > VK_KUDA_MAX_SSBO ||
        rec->scalar_count > VK_KUDA_MAX_PARAMS ||
        (uint32_t)rec->pointer_count + (uint32_t)rec->scalar_count > rec->nparams)
        return VK_KUDA_ERR_IMAGE;
    if (rec->local_size[0] == 0u || rec->local_size[1] == 0u || rec->local_size[2] == 0u)
        return VK_KUDA_ERR_IMAGE;
    if (rec->pc_count > VK_KUDA_MAX_PC ||
        rec->pc_bytes != (uint32_t)rec->pc_count * 4u ||
        rec->pc_bytes > 128u)
        return VK_KUDA_ERR_IMAGE;

    for (i = 0; i < rec->nparams; i++) {
        if (rec->params[i].ordinal != i)
            return VK_KUDA_ERR_IMAGE;
        if (rec->params[i].size != 4u && rec->params[i].size != 8u)
            return VK_KUDA_ERR_IMAGE;
    }
    for (i = 0; i < rec->pointer_count; i++) {
        uint16_t ord = rec->pointer_ordinals[i];
        if (ord >= rec->nparams || rec->params[ord].size != 8u)
            return VK_KUDA_ERR_IMAGE;
    }
    for (i = 0; i < rec->pc_count; i++) {
        const struct vk_kuda_pc_field *pf = &rec->pc_fields[i];
        if (pf->kind > VK_KUDA_PC_NULL_MASK ||
            pf->size != 4u ||
            pf->offset != i * 4u)
            return VK_KUDA_ERR_IMAGE;
        if (pf->kind == VK_KUDA_PC_SCALAR) {
            if (pf->param_ordinal >= rec->nparams ||
                rec->params[pf->param_ordinal].size != 4u)
                return VK_KUDA_ERR_IMAGE;
        }
    }

    if ((rec->spv_offset & 3u) != 0u ||
        (rec->spv_bytes & 3u) != 0u ||
        rec->spv_bytes < 20u)
        return VK_KUDA_ERR_IMAGE;
    if ((size_t)rec->spv_offset > payload_size ||
        (size_t)rec->spv_bytes > payload_size - (size_t)rec->spv_offset)
        return VK_KUDA_ERR_IMAGE;
    if (rd32(payload + rec->spv_offset) != VK_KUDA_SPV_MAGIC)
        return VK_KUDA_ERR_IMAGE;
    return VK_KUDA_OK;
}

int vk_kuda_probe(const void *image, size_t size)
{
    const uint8_t *p = (const uint8_t *)image;
    if (!p || size < KVK_HDR_BYTES)
        return 0;
    return rd32(p + 0) == VK_KUDA_MAGIC && rd32(p + 4) == VK_KUDA_VERSION;
}

size_t vk_kuda_image_size(const void *image, size_t size)
{
    struct vk_kuda_header hdr;
    size_t pbase = 0, psize = 0;
    if (parse_header_checked((const uint8_t *)image, size, &hdr, &pbase, &psize) != VK_KUDA_OK)
        return 0;
    return (size_t)hdr.total_bytes;
}

int vk_kuda_validate(const void *image, size_t size,
                     struct vk_kuda_header *out_hdr)
{
    const uint8_t *p = (const uint8_t *)image;
    struct vk_kuda_header hdr;
    size_t pbase = 0, psize = 0;
    uint32_t i, j;

    if (parse_header_checked(p, size, &hdr, &pbase, &psize) != VK_KUDA_OK)
        return VK_KUDA_ERR_IMAGE;

    for (i = 0; i < hdr.kernel_count; i++) {
        struct vk_kuda_kernel rec;
        const uint8_t *ri = p + KVK_HDR_BYTES + (size_t)i * KVK_KERNEL_BYTES;
        decode_kernel(ri, &rec);
        if (validate_record(&rec, p + pbase, psize) != VK_KUDA_OK)
            return VK_KUDA_ERR_IMAGE;
        for (j = 0; j < i; j++) {
            const uint8_t *rj = p + KVK_HDR_BYTES + (size_t)j * KVK_KERNEL_BYTES;
            if (strncmp(rec.name, (const char *)rj, VK_KUDA_NAME_MAX) == 0)
                return VK_KUDA_ERR_IMAGE;
        }
    }

    if (out_hdr) *out_hdr = hdr;
    return VK_KUDA_OK;
}

int vk_kuda_get_kernel(const void *image, size_t size, uint32_t index,
                       struct vk_kuda_kernel *out_rec,
                       const uint8_t **out_spv, size_t *out_spv_bytes)
{
    const uint8_t *p = (const uint8_t *)image;
    struct vk_kuda_header hdr;
    struct vk_kuda_kernel rec;
    size_t pbase = 0, psize = 0;

    if (parse_header_checked(p, size, &hdr, &pbase, &psize) != VK_KUDA_OK)
        return VK_KUDA_ERR_IMAGE;
    if (index >= hdr.kernel_count)
        return VK_KUDA_ERR_NOT_FOUND;

    decode_kernel(p + KVK_HDR_BYTES + (size_t)index * KVK_KERNEL_BYTES, &rec);
    if (validate_record(&rec, p + pbase, psize) != VK_KUDA_OK)
        return VK_KUDA_ERR_IMAGE;

    if (out_rec) *out_rec = rec;
    if (out_spv) *out_spv = p + pbase + rec.spv_offset;
    if (out_spv_bytes) *out_spv_bytes = rec.spv_bytes;
    return VK_KUDA_OK;
}

int vk_kuda_find_kernel(const void *image, size_t size, const char *name,
                        struct vk_kuda_kernel *out_rec,
                        const uint8_t **out_spv, size_t *out_spv_bytes)
{
    const uint8_t *p = (const uint8_t *)image;
    struct vk_kuda_header hdr;
    size_t pbase = 0, psize = 0;
    uint32_t i;

    if (!name || name[0] == '\0')
        return VK_KUDA_ERR_NOT_FOUND;
    if (parse_header_checked(p, size, &hdr, &pbase, &psize) != VK_KUDA_OK)
        return VK_KUDA_ERR_IMAGE;

    for (i = 0; i < hdr.kernel_count; i++) {
        const uint8_t *ri = p + KVK_HDR_BYTES + (size_t)i * KVK_KERNEL_BYTES;
        if (ri[VK_KUDA_NAME_MAX - 1u] != '\0')
            return VK_KUDA_ERR_IMAGE;
        if (strcmp((const char *)ri, name) == 0) {
            return vk_kuda_get_kernel(image, size, i, out_rec, out_spv, out_spv_bytes);
        }
    }
    return VK_KUDA_ERR_NOT_FOUND;
}
