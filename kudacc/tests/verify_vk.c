/*
 * verify_vk.c - Host structural validator for kudacc-vk KVK1 images and
 * kfatbin containers carrying a KFATBIN_KIND_VK payload.
 *
 *   verify_vk <out.kvk | out.kfatbin> [sidecar.kmeta]
 *
 * Validates the KVK1 image using the freestanding libkuda parser
 * (vk_kuda_probe / vk_kuda_image_size / vk_kuda_validate / vk_kuda_get_kernel
 * / vk_kuda_find_kernel), checking header, kernel records, parameter and
 * push-constant layouts (<= 128 B Vulkan 1.1 minimum), unique kernel names,
 * and every embedded SPIR-V module's bounds, alignment, and magic word
 * (0x07230203).  When a kmeta sidecar is supplied, cross-checks that every
 * sidecar kernel appears in the KVK1 image with matching metadata.
 */
#include "vk_kuda_image.h"
#include "kmeta.h"
#include "kfatbin.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(cond) do { if (!(cond)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); \
} } while (0)

static uint8_t *slurp(const char *p, size_t *n)
{
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END);
    long s = ftell(f);
    fseek(f, 0, SEEK_SET);
    CK(s >= 0);
    uint8_t *b = (uint8_t *)malloc((size_t)s + 1);
    CK(b != NULL);
    if (s > 0) CK(fread(b, 1, (size_t)s, f) == (size_t)s);
    b[s] = 0;
    fclose(f);
    *n = (size_t)s;
    return b;
}

int main(int argc, char **argv)
{
    CK(argc >= 2);
    size_t raw_n = 0;
    uint8_t *raw = slurp(argv[1], &raw_n);

    const uint8_t *buf = raw;
    size_t n = raw_n;
    if (kfatbin_probe(raw, raw_n) == 1) {
        const uint8_t *sel = NULL;
        size_t sel_n = 0;
        CK(kfatbin_select(raw, raw_n, KFATBIN_ARCH_VK, &sel, &sel_n) == KFATBIN_OK);
        buf = sel;
        n = sel_n;
    }

    struct vk_kuda_header hdr;
    CK(vk_kuda_probe(buf, n) == 1);
    CK(vk_kuda_validate(buf, n, &hdr) == VK_KUDA_OK);
    CK(vk_kuda_image_size(buf, n) == (size_t)hdr.total_bytes);

    if (argc >= 3) {
        size_t sn = 0;
        uint8_t *sc = slurp(argv[2], &sn);
        struct kmeta_header kh;
        CK(sn >= sizeof kh);
        memcpy(&kh, sc, sizeof kh);
        CK(kh.magic == KMETA_MAGIC && kh.version == KMETA_VERSION);
        CK(hdr.kernel_count == kh.kernel_count);
        for (uint32_t i = 0; i < kh.kernel_count; i++) {
            struct kmeta_kernel kk;
            struct vk_kuda_kernel vr;
            memcpy(&kk, sc + sizeof kh + (size_t)i * sizeof kk, sizeof kk);
            CK(vk_kuda_get_kernel(buf, n, i, &vr, NULL, NULL) == VK_KUDA_OK);
            CK(strcmp(vr.name, kk.name) == 0);
            CK(vr.nparams == kk.nparams);
            CK(vr.pointer_count == kk.pointer_count);
            CK(vr.scalar_count == kk.scalar_count);
            CK(vr.shared_size == kk.shared_size);
            CK(vr.uses_shuffle == kk.uses_shuffle);
            CK(memcmp(vr.local_size, kk.local_size, sizeof vr.local_size) == 0);
        }
        printf("sidecar: %u/%u kernels matched\n", hdr.kernel_count, kh.kernel_count);
        free(sc);
    }

    for (uint32_t i = 0; i < hdr.kernel_count; i++) {
        struct vk_kuda_kernel rec, found;
        const uint8_t *spv = NULL, *fspv = NULL;
        size_t spv_n = 0, fspv_n = 0;
        CK(vk_kuda_get_kernel(buf, n, i, &rec, &spv, &spv_n) == VK_KUDA_OK);
        CK(spv != NULL && spv_n == (size_t)rec.spv_bytes);
        CK(vk_kuda_find_kernel(buf, n, rec.name, &found, &fspv, &fspv_n) == VK_KUDA_OK);
        CK(fspv == spv && fspv_n == spv_n && strcmp(found.name, rec.name) == 0);

        printf("  %-24s ssbo=%u scalars=%2u pc=%3uB local=%ux%ux%u smem=%5uB shfl=%u spv=%5uB\n",
               rec.name, rec.pointer_count, rec.scalar_count, rec.pc_bytes,
               rec.local_size[0], rec.local_size[1], rec.local_size[2],
               rec.shared_size, rec.uses_shuffle, rec.spv_bytes);
    }
    CK(vk_kuda_get_kernel(buf, n, hdr.kernel_count, NULL, NULL, NULL) == VK_KUDA_ERR_NOT_FOUND);
    CK(vk_kuda_find_kernel(buf, n, "__no_such_kernel__", NULL, NULL, NULL) == VK_KUDA_ERR_NOT_FOUND);

    printf("vk OK: arch=%u, %u kernels, %u bytes — ALL VALIDATED\n",
           KFATBIN_ARCH_VK, hdr.kernel_count, hdr.total_bytes);
    free(raw);
    return 0;
}
