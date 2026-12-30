/*
 * cubin.c - NVIDIA cubin (KUDA ELF64) parser.  See cubin.h for the format
 * notes; field semantics were verified against real sm_75/sm_61 cubins
 * (CuAssembler TestData) and CuAssembler's CuNVInfo.py attribute decoder.
 *
 * Pure C, no OS dependencies: builds for the target and for host unit tests.
 */
#include "cubin.h"
#include <string.h>

#define EM_KUDA 190

/* .nv.info attribute ids (key = id<<8 | fmt) */
#define EIATTR_PARAM_CBANK        0x0a
#define EIATTR_FRAME_SIZE         0x11
#define EIATTR_MIN_STACK_SIZE     0x12
#define EIATTR_KPARAM_INFO        0x17
#define EIATTR_CBANK_PARAM_SIZE   0x19
#define EIATTR_EXIT_INSTR_OFFSETS 0x1c
#define EIATTR_CRS_STACK_SIZE     0x1e
#define EIATTR_REGCOUNT           0x2f

#define SHT_PROGBITS    1
#define SHT_SYMTAB      2
#define SHT_STRTAB      3
#define SHT_RELA        4
#define SHT_NOBITS      8
#define SHT_REL         9
#define SHT_KUDA_INFO   0x70000000u
#define SHF_EXECINSTR   0x4
#define STT_FUNC        2
#define STT_OBJECT      1

/* sm_8x ELF relocation type: full 64-bit device address (cuobjdump prints
 * it as R_CUDA_64; readelf calls type 2 "unrecognized"). */
#define R_CUDA_64       2

/* Cap on module-scope device storage (.nv.global.init + .nv.global). */
#define KUBIN_GLOBAL_MAX 0x1000000u

static uint16_t rd16(const uint8_t *p)
{
    return (uint16_t)(p[0] | (p[1] << 8));
}

static uint32_t rd32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t rd64(const uint8_t *p)
{
    return (uint64_t)rd32(p) | ((uint64_t)rd32(p + 4) << 32);
}

struct elf {
    const uint8_t *data;
    size_t size;
    uint64_t shoff;
    uint16_t shentsize, shnum, shstrndx;
    uint64_t phoff;
    uint16_t phentsize, phnum;
    const uint8_t *shstr;
    uint64_t shstr_size;
    const uint8_t *symtab;
    uint64_t symtab_size;
    const uint8_t *strtab;
    uint64_t strtab_size;
};

static const uint8_t *sec_hdr(const struct elf *e, unsigned i)
{
    return e->data + e->shoff + (uint64_t)i * e->shentsize;
}

/* Section name, or NULL if the string table is inconsistent. */
static const char *sec_name(const struct elf *e, unsigned i)
{
    uint32_t off = rd32(sec_hdr(e, i));
    if (off >= e->shstr_size)
        return NULL;
    const char *s = (const char *)e->shstr + off;
    size_t max = e->shstr_size - off;
    size_t k = 0;
    while (k < max && s[k])
        k++;
    if (k == max)
        return NULL;
    return s;
}

static const char *sym_name(const struct elf *e, uint32_t off)
{
    if (off >= e->strtab_size)
        return NULL;
    const char *s = (const char *)e->strtab + off;
    size_t max = e->strtab_size - off;
    size_t k = 0;
    while (k < max && s[k])
        k++;
    if (k == max)
        return NULL;
    return s;
}

static int elf_open(struct elf *e, const void *data, size_t size)
{
    memset(e, 0, sizeof(*e));
    if (size < 64)
        return KUBIN_ERR_IMAGE;
    const uint8_t *d = (const uint8_t *)data;
    if (d[0] != 0x7f || d[1] != 'E' || d[2] != 'L' || d[3] != 'F')
        return KUBIN_ERR_IMAGE;
    if (d[4] != 2 || d[5] != 1) /* ELFCLASS64, ELFDATA2LSB */
        return KUBIN_ERR_IMAGE;
    if (rd16(d + 18) != EM_KUDA)
        return KUBIN_ERR_IMAGE;
    if (rd16(d + 16) != 2) /* ET_EXEC */
        return KUBIN_ERR_IMAGE;

    e->data = d;
    e->size = size;
    e->shoff = rd64(d + 40);
    e->shentsize = rd16(d + 58);
    e->shnum = rd16(d + 60);
    e->shstrndx = rd16(d + 62);
    if (e->shentsize < 64 || e->shnum == 0 || e->shstrndx >= e->shnum)
        return KUBIN_ERR_IMAGE;
    if (e->shoff > size || (uint64_t)e->shnum * e->shentsize > size - e->shoff)
        return KUBIN_ERR_IMAGE;
    e->phoff = rd64(d + 32);
    e->phentsize = rd16(d + 54);
    e->phnum = rd16(d + 56);
    if (e->phnum) {
        if (e->phentsize < 56 || e->phoff > size ||
            (uint64_t)e->phnum * e->phentsize > size - e->phoff)
            return KUBIN_ERR_IMAGE;
    }

    /* Bounds-check every section that has file contents before any pointer
     * into the image is formed from its offset. */
    for (unsigned i = 0; i < e->shnum; i++) {
        const uint8_t *s = sec_hdr(e, i);
        uint64_t off = rd64(s + 24), sz = rd64(s + 32);
        if (rd32(s + 4) != SHT_NOBITS && (off > size || sz > size - off))
            return KUBIN_ERR_IMAGE;
    }

    const uint8_t *sh = sec_hdr(e, e->shstrndx);
    if (rd32(sh + 4) != SHT_STRTAB)
        return KUBIN_ERR_IMAGE;
    e->shstr = d + rd64(sh + 24);
    e->shstr_size = rd64(sh + 32);

    for (unsigned i = 0; i < e->shnum; i++) {
        const uint8_t *s = sec_hdr(e, i);
        if (rd32(s + 4) != SHT_SYMTAB)
            continue;
        uint32_t link = rd32(s + 40);
        if (link >= e->shnum || rd64(s + 56) != 24)
            return KUBIN_ERR_IMAGE;
        const uint8_t *st = sec_hdr(e, link);
        if (rd32(st + 4) != SHT_STRTAB)
            return KUBIN_ERR_IMAGE;
        e->symtab = d + rd64(s + 24);
        e->symtab_size = rd64(s + 32);
        e->strtab = d + rd64(st + 24);
        e->strtab_size = rd64(st + 32);
    }
    if (!e->symtab)
        return KUBIN_ERR_IMAGE;
    return KUBIN_OK;
}

static struct cubin_kernel *kernel_by_name(struct cubin_image *img,
                                           const char *name)
{
    for (int i = 0; i < img->nkernels; i++)
        if (strcmp(img->kernels[i].name, name) == 0)
            return &img->kernels[i];
    return NULL;
}

static struct cubin_kernel *kernel_by_sym(struct cubin_image *img, uint32_t sym)
{
    for (int i = 0; i < img->nkernels; i++)
        if (img->kernels[i].sym_index == sym)
            return &img->kernels[i];
    return NULL;
}

/* Find the global entry symbol for .text section `si`: STT_FUNC, defined in
 * that section, not a local '$'-prefixed device helper. */
static int kernel_symbol(const struct elf *e, unsigned si, const char *name)
{
    uint64_t n = e->symtab_size / 24;
    for (uint64_t j = 0; j < n; j++) {
        const uint8_t *sym = e->symtab + j * 24;
        if ((sym[4] & 0xf) != STT_FUNC || rd16(sym + 6) != si)
            continue;
        const char *sn = sym_name(e, rd32(sym));
        if (sn && sn[0] != '$' && strcmp(sn, name) == 0)
            return (int)j;
    }
    return -1;
}

struct attr {
    uint16_t id;
    uint16_t hval;              /* fmt 2/3 */
    const uint8_t *sval;        /* fmt 4: nval little-endian u32, unaligned */
    uint16_t nval;              /* fmt 4 element count */
};

/* Decode one attribute at *pos; advances *pos.  Returns 0 on success. */
static int attr_next(const uint8_t *p, size_t n, size_t *pos, struct attr *a)
{
    size_t off = *pos;
    if (off + 4 > n)
        return KUBIN_ERR_IMAGE;
    uint16_t key = rd16(p + off);
    uint16_t fmt = key & 0xff;
    a->id = key >> 8;
    a->hval = 0;
    a->sval = NULL;
    a->nval = 0;
    off += 2;
    if (fmt == 1) {
        off += 2;
    } else if (fmt == 2 || fmt == 3) {
        if (off + 2 > n)
            return KUBIN_ERR_IMAGE;
        a->hval = rd16(p + off);
        off += 2;
    } else if (fmt == 4) {
        if (off + 2 > n)
            return KUBIN_ERR_IMAGE;
        uint16_t len = rd16(p + off);
        off += 2;
        if ((len & 3) || off + len > n)
            return KUBIN_ERR_IMAGE;
        a->nval = len / 4;
        a->sval = p + off;
        off += len;
    } else {
        return KUBIN_ERR_UNSUPPORTED;
    }
    if (off > n)
        return KUBIN_ERR_IMAGE;
    *pos = off;
    return KUBIN_OK;
}

static uint32_t attr_u32(const struct attr *a, unsigned i)
{
    return rd32(a->sval + i * 4);
}

static int parse_kparam(struct cubin_kernel *k, const struct attr *a)
{
    if (a->nval % 3)
        return KUBIN_ERR_IMAGE;
    unsigned n = a->nval / 3;
    for (unsigned i = 0; i < n; i++) {
        uint32_t w1 = attr_u32(a, i * 3 + 1);
        uint32_t w2 = attr_u32(a, i * 3 + 2);
        uint16_t ordinal = w1 & 0xffff;
        uint16_t offset = w1 >> 16;
        /* w2 = (size << 18) | (1 << 16) | 0xf000 | (space << 8).  The size field
         * is 14 bits wide: measured 1/2/4/8/16-byte scalars and 72/256-byte
         * by-value structs from nvcc 13.5 (tests/fixtures/abi_probe.cu).  sm_121
         * fills the address-space nibble (5 = global for pointer params), so
         * only the 0xf00f frame bits and the low byte are fixed. */
        uint32_t szfield = w2 >> 16;
        if ((w2 & 0xf0ffu) != 0xf000u || (szfield & 3) != 1)
            return KUBIN_ERR_UNSUPPORTED;
        uint16_t size = szfield >> 2;
        if (ordinal >= KUBIN_MAX_PARAMS)
            return KUBIN_ERR_RESOURCES;
        /* One KPARAM_INFO attribute per parameter: a repeated ordinal can
         * only be seen through the kernel's accumulated table. */
        if (size == 0 || k->params[ordinal].size != 0)
            return KUBIN_ERR_IMAGE;
        k->params[ordinal].ordinal = ordinal;
        k->params[ordinal].offset = offset;
        k->params[ordinal].size = size;
        if (ordinal + 1 > k->nparams)
            k->nparams = ordinal + 1;
    }
    /* nvcc emits KPARAM_INFO for unused parameters too (measured); a gap
     * would keep size 0 and is skipped when packing, with the caller's
     * kernelParams array still indexed by ordinal. */
    return KUBIN_OK;
}

static int parse_nvinfo_kernel(struct cubin_kernel *k, const uint8_t *p,
                               size_t n)
{
    size_t pos = 0;
    struct attr a;
    int have_cbank = 0, have_kparam = 0;
    uint16_t cbank_total = 0;
    while (pos < n) {
        int rc = attr_next(p, n, &pos, &a);
        if (rc)
            return rc;
        switch (a.id) {
        case EIATTR_PARAM_CBANK:
            if (a.nval != 2)
                return KUBIN_ERR_IMAGE;
            k->param_base = attr_u32(&a, 1) & 0xffff;
            cbank_total = attr_u32(&a, 1) >> 16;
            have_cbank = 1;
            break;
        case EIATTR_CBANK_PARAM_SIZE:
            k->param_total = a.hval;
            break;
        case EIATTR_KPARAM_INFO: {
            int rc = parse_kparam(k, &a);
            if (rc)
                return rc;
            have_kparam = 1;
            break;
        }
        case EIATTR_CRS_STACK_SIZE:
            if (a.nval != 1 || attr_u32(&a, 0) > 0xffff)
                return KUBIN_ERR_IMAGE;
            k->crs_size = attr_u32(&a, 0);
            break;
        case EIATTR_EXIT_INSTR_OFFSETS:
            for (unsigned i = 0; i < a.nval && k->nexit < KUBIN_MAX_EXITS; i++)
                k->exit_offsets[k->nexit++] = attr_u32(&a, i);
            break;
        default:
            break; /* unknown attributes are skipped (forward compat) */
        }
    }
    if (have_cbank && k->param_total == 0)
        k->param_total = cbank_total;
    if (k->param_total > 0 && !have_kparam)
        return KUBIN_ERR_IMAGE;
    for (unsigned i = 0; i < k->nparams; i++) {
        uint32_t end = (uint32_t)k->params[i].offset + k->params[i].size;
        if (end > k->param_total)
            return KUBIN_ERR_IMAGE;
    }
    return KUBIN_OK;
}

static int parse_nvinfo_global(struct cubin_image *img, const uint8_t *p,
                               size_t n)
{
    size_t pos = 0;
    struct attr a;
    while (pos < n) {
        int rc = attr_next(p, n, &pos, &a);
        if (rc)
            return rc;
        if (a.nval != 2)
            continue;
        struct cubin_kernel *k = kernel_by_sym(img, attr_u32(&a, 0));
        if (!k)
            continue;
        uint32_t v = attr_u32(&a, 1);
        if (a.id == EIATTR_REGCOUNT && k->reg_count == 0) {
            if (v > 0xffff)
                return KUBIN_ERR_IMAGE;
            k->reg_count = v;
        } else if (a.id == EIATTR_FRAME_SIZE || a.id == EIATTR_MIN_STACK_SIZE) {
            if (v > 0xffff)
                return KUBIN_ERR_UNSUPPORTED;
            if (a.id == EIATTR_FRAME_SIZE)
                k->frame_size = v;
            else
                k->min_stack = v;
        }
    }
    return KUBIN_OK;
}

int cubin_parse(struct cubin_image *img, const void *data, size_t size)
{
    struct elf e;
    int rc = elf_open(&e, data, size);
    if (rc)
        return rc;

    memset(img, 0, sizeof(*img));
    img->data = (const uint8_t *)data;
    img->size = size;
    /* ELF abiversion <=7: sm in e_flags bits 7:0; ABI 8 (KUDA 13): bits 15:8. */
    uint32_t flags = rd32(e.data + 48);
    img->sm = e.data[8] >= 8 ? (flags >> 8) & 0xff : flags & 0xff;

    /* Pass 1: kernels from .text.<name> sections. */
    for (unsigned i = 0; i < e.shnum; i++) {
        const uint8_t *s = sec_hdr(&e, i);
        if (rd32(s + 4) != SHT_PROGBITS || !(rd64(s + 8) & SHF_EXECINSTR))
            continue;
        const char *name = sec_name(&e, i);
        if (!name || strncmp(name, ".text.", 6) != 0)
            continue;
        name += 6;
        int sym = kernel_symbol(&e, i, name);
        if (sym < 0)
            return KUBIN_ERR_IMAGE;
        if (img->nkernels >= KUBIN_MAX_KERNELS)
            return KUBIN_ERR_RESOURCES;
        struct cubin_kernel *k = &img->kernels[img->nkernels++];
        size_t len = strlen(name);
        if (len >= KUBIN_NAME_MAX)
            return KUBIN_ERR_RESOURCES;
        memcpy(k->name, name, len + 1);
        k->sym_index = sym;
        k->text = e.data + rd64(s + 24);
        k->text_size = rd64(s + 32);
        k->reg_count = rd32(s + 44) >> 24; /* .text sh_info high byte */
    }
    if (img->nkernels == 0)
        return KUBIN_ERR_IMAGE;

    /* Pass 2: metadata sections. */
    unsigned ginit_sh = 0, gbss_sh = 0; /* section indices of the globals */
    for (unsigned i = 0; i < e.shnum; i++) {
        const uint8_t *s = sec_hdr(&e, i);
        uint32_t type = rd32(s + 4);
        const char *name = sec_name(&e, i);
        if (!name)
            return KUBIN_ERR_IMAGE;
        uint64_t sz = rd64(s + 32);
        /* SHT_NOBITS sections have a size but no (validated) file contents. */
        const uint8_t *p = type == SHT_NOBITS ? NULL : e.data + rd64(s + 24);

        if (type == SHT_KUDA_INFO) {
            if (strcmp(name, ".nv.info") == 0) {
                rc = parse_nvinfo_global(img, p, sz);
            } else if (strncmp(name, ".nv.info.", 9) == 0) {
                struct cubin_kernel *k = kernel_by_name(img, name + 9);
                if (!k)
                    continue;
                rc = parse_nvinfo_kernel(k, p, sz);
            } else {
                continue;
            }
            if (rc)
                return rc;
        } else if (type == SHT_NOBITS && strncmp(name, ".nv.shared.", 11) == 0) {
            struct cubin_kernel *k = kernel_by_name(img, name + 11);
            if (sz > UINT32_MAX)
                return KUBIN_ERR_IMAGE;
            if (k)
                k->shared_size = sz;
        } else if (type == SHT_PROGBITS && strncmp(name, ".nv.constant", 12) == 0 &&
                   name[12] >= '0' && name[12] < '0' + KUBIN_NUM_CBANKS &&
                   (name[13] == '\0' || name[13] == '.')) {
            struct cubin_cbank *b = NULL;
            if (name[13] == '\0') {
                b = &img->cbank[name[12] - '0'];
            } else {
                struct cubin_kernel *k = kernel_by_name(img, name + 14);
                if (k)
                    b = &k->cbank[name[12] - '0'];
            }
            if (b) {
                if (sz > 0x10000) /* a constant bank is at most 64KB */
                    return KUBIN_ERR_IMAGE;
                b->data = p;
                b->size = sz;
            }
        } else if (type == SHT_PROGBITS && strcmp(name, ".nv.global.init") == 0) {
            if (sz > KUBIN_GLOBAL_MAX)
                return KUBIN_ERR_UNSUPPORTED;
            img->global_init = p;
            img->global_init_size = sz;
            ginit_sh = i;
        } else if (type == SHT_NOBITS && strcmp(name, ".nv.global") == 0) {
            if (sz > KUBIN_GLOBAL_MAX)
                return KUBIN_ERR_UNSUPPORTED;
            img->global_bss_size = sz;
            gbss_sh = i;
        } else if (type == SHT_REL || type == SHT_RELA) {
            /* Relocations against debug sections never reach the device. */
            uint32_t target = rd32(s + 44);
            uint64_t entsize = rd64(s + 56);
            if (target >= e.shnum || entsize == 0)
                return KUBIN_ERR_IMAGE;
            const char *tname = sec_name(&e, target);
            if (!tname)
                return KUBIN_ERR_IMAGE;
            if (strncmp(tname, ".debug", 6) != 0)
                img->nrelocs += (uint32_t)(sz / entsize);
        }
    }
    /* Pass 3: decode the relocation entries counted in pass 2.  Only the
     * bank-4 address-table pattern is resolved: an R_CUDA_64 entry patching
     * the device address of a module-scope object (.nv.global.init /
     * .nv.global symbol) into the module-wide .nv.constant4.  Every other
     * entry stays unsupported so the loader keeps refusing it. */
    for (unsigned i = 0; i < e.shnum; i++) {
        const uint8_t *s = sec_hdr(&e, i);
        uint32_t type = rd32(s + 4);
        if (type != SHT_REL && type != SHT_RELA)
            continue;
        uint32_t target = rd32(s + 44);
        uint64_t entsize = rd64(s + 56);
        if (target >= e.shnum || entsize == 0)
            return KUBIN_ERR_IMAGE;
        const char *tname = sec_name(&e, target);
        if (!tname || strncmp(tname, ".debug", 6) == 0)
            continue;
        int bank = strcmp(tname, ".nv.constant4") == 0 ? 4 : -1;
        const uint8_t *p = e.data + rd64(s + 24);
        uint64_t n = rd64(s + 32) / entsize;
        for (uint64_t j = 0; j < n && img->nreloc_entries < KUBIN_MAX_RELOCS;
             j++) {
            struct cubin_reloc *r = &img->relocs[img->nreloc_entries++];
            r->bank = bank;
            if (type != SHT_REL || entsize != 16 || bank != 4)
                continue; /* only SHT_REL into module bank 4 is implemented */
            uint64_t off = rd64(p + j * 16);
            uint64_t info = rd64(p + j * 16 + 8);
            r->sym_index = (uint32_t)(info >> 32);
            r->type = (uint32_t)info;
            if (r->type != R_CUDA_64 || (off & 7) ||
                off + 8 > img->cbank[4].size || img->cbank[4].data == NULL)
                continue;
            r->offset = (uint32_t)off;
            if (r->sym_index >= e.symtab_size / 24)
                continue;
            const uint8_t *sym = e.symtab + (uint64_t)r->sym_index * 24;
            uint16_t shndx = rd16(sym + 6);
            if ((sym[4] & 0xf) != STT_OBJECT ||
                (shndx != ginit_sh && shndx != gbss_sh) || shndx == 0)
                continue;
            uint64_t svalue = rd64(sym + 8), ssize = rd64(sym + 16);
            uint32_t secsz = shndx == ginit_sh ? img->global_init_size
                                               : img->global_bss_size;
            /* SHT_REL: the addend is the 8 bytes already in the slot. */
            r->addend = rd64(img->cbank[4].data + r->offset);
            if (svalue > secsz || r->addend > secsz - svalue ||
                ssize > secsz - svalue - r->addend)
                continue;
            r->global_offset = (uint32_t)svalue;
            if (shndx == gbss_sh)
                r->global_offset += (img->global_init_size + 15u) & ~15u;
            r->supported = 1;
        }
    }
    for (int i = 0; i < img->nkernels; i++) {
        const struct cubin_kernel *k = &img->kernels[i];
        if (k->param_total &&
            (uint32_t)k->param_base + k->param_total > k->cbank[0].size)
            return KUBIN_ERR_IMAGE; /* param window outside constant bank 0 */
    }
    return KUBIN_OK;
}

size_t cubin_image_size(const void *data, size_t probe_size)
{
    struct elf e;
    if (elf_open(&e, data, probe_size))
        return 0;
    uint64_t extent = e.shoff + (uint64_t)e.shnum * e.shentsize;
    if (e.phnum) {
        uint64_t phend = e.phoff + (uint64_t)e.phnum * e.phentsize;
        if (phend > extent)
            extent = phend;
    }
    for (unsigned i = 0; i < e.shnum; i++) {
        const uint8_t *s = sec_hdr(&e, i);
        if (rd32(s + 4) == SHT_NOBITS)
            continue;
        uint64_t end = rd64(s + 24) + rd64(s + 32);
        if (end > extent)
            extent = end;
    }
    if (extent > (64u << 20)) /* sanity cap: 64 MB */
        return 0;
    return (size_t)extent;
}

int cubin_needs_relocation(const struct cubin_image *img)
{
    return img->nrelocs || img->global_init_size || img->global_bss_size;
}

int cubin_reloc_supported(const struct cubin_image *img)
{
    if (!cubin_needs_relocation(img))
        return 1;
    /* Entries beyond the decode cap were counted but never resolved. */
    if (img->nrelocs != img->nreloc_entries)
        return 0;
    for (uint32_t i = 0; i < img->nreloc_entries; i++)
        if (!img->relocs[i].supported)
            return 0;
    return 1;
}

uint32_t cubin_global_size(const struct cubin_image *img)
{
    /* .nv.global.init contents first, .nv.global (zeroed) 16-byte aligned
     * after them; reloc global_offset values use the same layout. */
    return ((img->global_init_size + 15u) & ~15u) + img->global_bss_size;
}

const struct cubin_kernel *cubin_find_kernel(const struct cubin_image *img,
                                             const char *name)
{
    for (int i = 0; i < img->nkernels; i++)
        if (strcmp(img->kernels[i].name, name) == 0)
            return &img->kernels[i];
    return NULL;
}

int cubin_pack_params(const struct cubin_kernel *k, void *const *params,
                      void *buf, size_t bufsize)
{
    if (k->nparams == 0)
        return KUBIN_OK;
    if (!params || !buf || bufsize < k->param_total)
        return KUBIN_ERR_IMAGE;
    memset(buf, 0, k->param_total);
    for (unsigned i = 0; i < k->nparams; i++) {
        const struct cubin_param *p = &k->params[i];
        if (p->size == 0)
            continue; /* not described by the cubin (unused parameter) */
        if (!params[i])
            return KUBIN_ERR_IMAGE;
        memcpy((uint8_t *)buf + p->offset, params[i], p->size);
    }
    return KUBIN_OK;
}