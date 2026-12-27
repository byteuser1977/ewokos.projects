/*
 * test_pack.c - host roundtrip test for the kudacc container writers against
 * the libkuda loaders: kfatbin pack -> probe/select, NVIDIA fatbin wrap ->
 * fatbin_select, plus truncated/malformed negatives.
 */
#include "../src/kfatbin_pack.h"
#include "kfatbin.h"
#include "fatbin.h"
#include "vk_kuda_image.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail;
static void check(int cond, const char *what)
{
    if (!cond) { printf("  FAIL: %s\n", what); g_fail++; }
    else       printf("  ok:   %s\n", what);
}

static void init_vk_kernel(struct vk_kuda_kernel *k, const char *name,
                           uint32_t spv_off, uint32_t spv_bytes)
{
    memset(k, 0, sizeof *k);
    snprintf(k->name, sizeof k->name, "%s", name);
    k->local_size[0] = 64;
    k->local_size[1] = 1;
    k->local_size[2] = 1;
    k->spv_offset = spv_off;
    k->spv_bytes = spv_bytes;
    k->nparams = 2;
    k->pointer_count = 1;
    k->scalar_count = 1;
    k->pc_count = 2;
    k->pc_bytes = 8;
    k->pointer_ordinals[0] = 0;

    k->params[0].ordinal = 0;
    k->params[0].kind = VK_KUDA_ARG_POINTER;
    k->params[0].size = 8;
    k->params[0].offset = 0;
    k->params[0].elem_size = 4;
    k->params[0].elem_base = VK_KUDA_ELEM_FLOAT;
    k->params[0].binding = 0;
    k->params[0].uniform_dword = 0xffffu;

    k->params[1].ordinal = 1;
    k->params[1].kind = VK_KUDA_ARG_SCALAR;
    k->params[1].size = 4;
    k->params[1].offset = 8;
    k->params[1].elem_base = VK_KUDA_ELEM_INT;
    k->params[1].binding = 0xffffu;
    k->params[1].uniform_dword = 0xffffu;

    k->pc_fields[0].kind = VK_KUDA_PC_SCALAR;
    k->pc_fields[0].param_ordinal = 1;
    k->pc_fields[0].offset = 0;
    k->pc_fields[0].size = 4;

    k->pc_fields[1].kind = VK_KUDA_PC_GDIM_X;
    k->pc_fields[1].param_ordinal = 0;
    k->pc_fields[1].offset = 4;
    k->pc_fields[1].size = 4;
}

static void test_vk_kuda_image(void)
{
    struct vk_kuda_header hdr, out_hdr;
    struct vk_kuda_kernel recs[2], got;
    uint32_t spv0[5] = { VK_KUDA_SPV_MAGIC, 0x00010300u, 0, 1, 0 };
    uint32_t spv1[6] = { VK_KUDA_SPV_MAGIC, 0x00010300u, 0, 2, 0, 0 };
    size_t hdr_and_recs = sizeof(hdr) + 2 * sizeof(recs[0]);
    size_t total = hdr_and_recs + sizeof(spv0) + sizeof(spv1);
    uint8_t *img = (uint8_t *)calloc(1, total);
    uint8_t *mut = (uint8_t *)malloc(total);
    const uint8_t *spv = NULL;
    size_t spv_n = 0;
    struct kudacc_image kimg;
    uint8_t *kfb = NULL;
    size_t kfb_n = 0;
    const uint8_t *sel = NULL;
    size_t sel_n = 0;

    check(img != NULL && mut != NULL, "kvk1 alloc");
    if (!img || !mut) { free(img); free(mut); return; }

    memset(&hdr, 0, sizeof hdr);
    hdr.magic = VK_KUDA_MAGIC;
    hdr.version = VK_KUDA_VERSION;
    hdr.header_bytes = (uint32_t)sizeof(hdr);
    hdr.kernel_count = 2;
    hdr.total_bytes = (uint32_t)total;
    init_vk_kernel(&recs[0], "k_alpha", 0, (uint32_t)sizeof(spv0));
    init_vk_kernel(&recs[1], "k_beta", (uint32_t)sizeof(spv0), (uint32_t)sizeof(spv1));

    memcpy(img, &hdr, sizeof hdr);
    memcpy(img + sizeof hdr, recs, sizeof recs);
    memcpy(img + hdr_and_recs, spv0, sizeof spv0);
    memcpy(img + hdr_and_recs + sizeof spv0, spv1, sizeof spv1);

    check(vk_kuda_probe(img, total) == 1, "kvk1 probe");
    check(vk_kuda_image_size(img, total) == total, "kvk1 image_size");
    check(vk_kuda_validate(img, total, &out_hdr) == VK_KUDA_OK &&
          out_hdr.kernel_count == 2 && out_hdr.total_bytes == total,
          "kvk1 validate");
    check(vk_kuda_get_kernel(img, total, 0, &got, &spv, &spv_n) == VK_KUDA_OK &&
          !strcmp(got.name, "k_alpha") && spv_n == sizeof(spv0) &&
          !memcmp(spv, spv0, spv_n), "kvk1 get_kernel[0]");
    check(vk_kuda_find_kernel(img, total, "k_beta", &got, &spv, &spv_n) == VK_KUDA_OK &&
          !strcmp(got.name, "k_beta") && spv_n == sizeof(spv1) &&
          !memcmp(spv, spv1, spv_n), "kvk1 find_kernel");
    check(vk_kuda_get_kernel(img, total, 2, NULL, NULL, NULL) == VK_KUDA_ERR_NOT_FOUND,
          "kvk1 index OOB");
    check(vk_kuda_find_kernel(img, total, "missing", NULL, NULL, NULL) == VK_KUDA_ERR_NOT_FOUND,
          "kvk1 missing kernel");

    /* Roundtrip through kfatbin pack -> select -> freestanding KVK1 parser */
    kimg.arch = KFATBIN_ARCH_VK;
    kimg.kind = KFATBIN_KIND_VK;
    kimg.data = img;
    kimg.size = total;
    kfb = kudacc_kfatbin_pack(&kimg, 1, &kfb_n);
    check(kfb != NULL &&
          kfatbin_select(kfb, kfb_n, KFATBIN_ARCH_VK, &sel, &sel_n) == KFATBIN_OK &&
          vk_kuda_validate(sel, sel_n, NULL) == VK_KUDA_OK &&
          vk_kuda_find_kernel(sel, sel_n, "k_beta", &got, &spv, &spv_n) == VK_KUDA_OK &&
          spv_n == sizeof(spv1),
          "kvk1 roundtrip inside kfatbin");
    free(kfb);

    /* Negative mutation checks: every malformed container must fail closed */
    check(vk_kuda_validate(img, total - 1, NULL) == VK_KUDA_ERR_IMAGE,
          "kvk1 truncated rejected");

    memcpy(mut, img, total);
    mut[0] ^= 0xff;
    check(vk_kuda_probe(mut, total) == 0 &&
          vk_kuda_validate(mut, total, NULL) == VK_KUDA_ERR_IMAGE,
          "kvk1 bad magic rejected");

    memcpy(mut, img, total);
    mut[4] = 99;
    check(vk_kuda_validate(mut, total, NULL) == VK_KUDA_ERR_IMAGE,
          "kvk1 bad version rejected");

    memcpy(mut, img, total);
    memset(mut + 12, 0, 4); /* kernel_count = 0 */
    check(vk_kuda_validate(mut, total, NULL) == VK_KUDA_ERR_IMAGE,
          "kvk1 zero kernel_count rejected");

    /* push-constant byte length > 128B (Vulkan 1.1 minimum) or mismatch */
    memcpy(mut, img, total);
    {
        struct vk_kuda_kernel bad = recs[0];
        bad.pc_count = VK_KUDA_MAX_PC + 1;
        bad.pc_bytes = (VK_KUDA_MAX_PC + 1) * 4u;
        memcpy(mut + sizeof hdr, &bad, sizeof bad);
    }
    check(vk_kuda_validate(mut, total, NULL) == VK_KUDA_ERR_IMAGE,
          "kvk1 >128B push-constant rejected");

    /* pointer ordinal pointing to a 4-byte scalar */
    memcpy(mut, img, total);
    {
        struct vk_kuda_kernel bad = recs[0];
        bad.pointer_ordinals[0] = 1;
        memcpy(mut + sizeof hdr, &bad, sizeof bad);
    }
    check(vk_kuda_validate(mut, total, NULL) == VK_KUDA_ERR_IMAGE,
          "kvk1 non-pointer ordinal rejected");

    /* unaligned SPIR-V offset */
    memcpy(mut, img, total);
    {
        struct vk_kuda_kernel bad = recs[1];
        bad.spv_offset += 2;
        bad.spv_bytes -= 4;
        memcpy(mut + sizeof hdr + sizeof bad, &bad, sizeof bad);
    }
    check(vk_kuda_validate(mut, total, NULL) == VK_KUDA_ERR_IMAGE,
          "kvk1 unaligned spv_offset rejected");

    /* out-of-bounds SPIR-V byte length */
    memcpy(mut, img, total);
    {
        struct vk_kuda_kernel bad = recs[1];
        bad.spv_bytes += 4;
        memcpy(mut + sizeof hdr + sizeof bad, &bad, sizeof bad);
    }
    check(vk_kuda_validate(mut, total, NULL) == VK_KUDA_ERR_IMAGE,
          "kvk1 OOB spv_bytes rejected");

    /* bad SPIR-V magic word */
    memcpy(mut, img, total);
    mut[hdr_and_recs] ^= 0x55;
    check(vk_kuda_validate(mut, total, NULL) == VK_KUDA_ERR_IMAGE,
          "kvk1 bad SPIR-V magic rejected");

    /* duplicate kernel name */
    memcpy(mut, img, total);
    {
        struct vk_kuda_kernel bad = recs[1];
        snprintf(bad.name, sizeof bad.name, "%s", "k_alpha");
        memcpy(mut + sizeof hdr + sizeof bad, &bad, sizeof bad);
    }
    check(vk_kuda_validate(mut, total, NULL) == VK_KUDA_ERR_IMAGE,
          "kvk1 duplicate kernel name rejected");

    free(mut);
    free(img);
}

int main(void)
{
    uint8_t cubin[101], q8b[57], kvk[73]; /* odd sizes exercise 8-byte alignment */
    struct kudacc_image images[3];
    uint8_t *packed, *wrapped;
    size_t pn = 0, wn = 0;
    const uint8_t *sel;
    size_t sel_n = 0;
    unsigned i;

    printf("kudacc pack test\n");
    for (i = 0; i < sizeof cubin; i++) cubin[i] = (uint8_t)(i * 7 + 1);
    for (i = 0; i < sizeof q8b; i++)   q8b[i] = (uint8_t)(i * 13 + 2);
    for (i = 0; i < sizeof kvk; i++)   kvk[i] = (uint8_t)(i * 17 + 3);

    images[0].arch = 87;  images[0].kind = KFATBIN_KIND_CUBIN;
    images[0].data = cubin; images[0].size = sizeof cubin;
    images[1].arch = 690; images[1].kind = KFATBIN_KIND_Q8B;
    images[1].data = q8b; images[1].size = sizeof q8b;
    images[2].arch = KFATBIN_ARCH_VK; images[2].kind = KFATBIN_KIND_VK;
    images[2].data = kvk; images[2].size = sizeof kvk;

    packed = kudacc_kfatbin_pack(images, 3, &pn);
    check(packed != NULL, "kfatbin pack");
    if (!packed) return 1;
    check(kfatbin_probe(packed, pn) == 1, "kfatbin probe");
    check(kfatbin_image_size(packed) == pn, "kfatbin image_size");
    check(kfatbin_entry_count(packed) == 3, "kfatbin entry_count");
    check(kfatbin_select(packed, pn, 87, &sel, &sel_n) == KFATBIN_OK &&
          sel_n == sizeof cubin && !memcmp(sel, cubin, sel_n),
          "kfatbin select sm_87 payload");
    check(kfatbin_select(packed, pn, 690, &sel, &sel_n) == KFATBIN_OK &&
          sel_n == sizeof q8b && !memcmp(sel, q8b, sel_n),
          "kfatbin select q8b payload");
    check(kfatbin_select(packed, pn, KFATBIN_ARCH_VK, &sel, &sel_n) == KFATBIN_OK &&
          sel_n == sizeof kvk && !memcmp(sel, kvk, sel_n),
          "kfatbin select vk payload");
    check(kfatbin_select(packed, pn, 80, &sel, &sel_n) == KFATBIN_ERR_NO_BINARY,
          "kfatbin missing arch");
    check(kfatbin_select(packed, pn - 1, 87, &sel, &sel_n) == KFATBIN_ERR_IMAGE,
          "kfatbin truncated");
    packed[0] ^= 0xff;
    check(kfatbin_select(packed, pn, 87, &sel, &sel_n) == KFATBIN_ERR_IMAGE,
          "kfatbin bad magic");
    packed[0] ^= 0xff;
    /* entry offset misalignment must be rejected */
    packed[12 + 8] |= 1;
    check(kfatbin_select(packed, pn, 87, &sel, &sel_n) == KFATBIN_ERR_IMAGE,
          "kfatbin unaligned entry offset");
    free(packed);

    check(kudacc_kfatbin_pack(images, 0, &pn) == NULL, "kfatbin empty rejected");
    images[1].size = 0;
    check(kudacc_kfatbin_pack(images, 2, &pn) == NULL, "kfatbin zero payload rejected");
    images[1].size = sizeof q8b;

    wrapped = kudacc_fatbin_wrap(cubin, sizeof cubin, 87, &wn);
    check(wrapped != NULL, "fatbin wrap");
    if (!wrapped) return 1;
    check(fatbin_probe(wrapped, wn) == 1, "fatbin probe");
    check(fatbin_image_size(wrapped) == wn, "fatbin image_size");
    check(fatbin_select(wrapped, wn, 87, &sel, &sel_n) == FATBIN_OK &&
          sel_n == ((sizeof cubin + 7) & ~(size_t)7) &&
          !memcmp(sel, cubin, sizeof cubin), "fatbin select sm_87 payload");
    check(fatbin_select(wrapped, wn, 90, &sel, &sel_n) == FATBIN_ERR_NO_BINARY,
          "fatbin other SM major");
    check(fatbin_select(wrapped, wn - 1, 87, &sel, &sel_n) == FATBIN_ERR_IMAGE,
          "fatbin truncated");
    free(wrapped);

    test_vk_kuda_image();

    if (g_fail) { printf("\n%d FAILED\n", g_fail); return 1; }
    printf("\nALL PACK CHECKS PASSED\n");
    return 0;
}