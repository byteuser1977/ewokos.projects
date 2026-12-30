/*
 * kudacc-m4 - kudacc backend executable: kmeta sidecar -> Apple9 m4k image.
 *
 * Compiles each kernel's embedded GLSL ES 3.20 compute shader through the
 * shared pglcompiler frontend + the vendored GravityLinux Apple9 engine
 * (m4_pglc.c: FE GLSL->NIR->the gallium-st NIR prep->agx_compile_apple9_tiny),
 * synthesizes the launch blob (m4_blob.c) and packs all in-subset kernels
 * into one m4k image (m4_kuda_header + records + main/launch payloads) that
 * the apple/m4 kuda BSP registers with the agx driver and dispatches through
 * agx_dispatch_kllm.
 *
 * Parameter placement mirrors the v3d backend (backends/v3d/main.c):
 *   pointer arg -> SSBO at its declared binding; the profile's native
 *                  package-argument order (resource_binding[]) is what the
 *                  launch literals carry, and the launcher binds buffer VAs
 *                  in pointer_ordinals[] order (agx_kjob.res_va[declared]).
 *   scalar arg  -> default-block uniform "p<ordinal>", lowered into the params
 *                  UBO at binding 3 (AGX_PARAMS_VA); rec.scalars[] records the
 *                  reflected dword so the launcher packs the per-job params
 *                  page (<= 256 bytes, the agx_dispatch_kllm limit).
 *   param window at param_base 0x160 holds every argument by ordinal so the
 *                  core can pack args (kuda_launch_cfg.params) exactly as the
 *                  cubin path does; rec.params[] records offset/size.
 *
 * gridDim/blockDim: no NIR rewrite - u_gdim{xyz}/u_bdim{xyz} stay ordinary
 * uniforms in the params UBO; the record carries their reflected dwords and
 * the launcher packs the dispatch grid / baked local_size per launch.
 *
 * Apple9 subset gate: no shared memory / barriers / warp shuffle / private
 * array derefs (the engine rejects them with a static reason), <= 8 package
 * resources, <= 1024 threads/workgroup, a launch blob <= 256 bytes (the
 * dynamic launch slot stride) and a params UBO <= 256 bytes.  Kernels outside
 * it are OMITTED from the image with an explicit notice - never silently
 * miscompiled; consumers guard the NULL function handle.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#include "kmeta.h"
#include "kmeta_contract.h"
#include "m4_pglc.h"
#include "m4_blob.h"
#include "m4_kuda_image.h"

static void die(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "kudacc-m4: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

static uint8_t *read_file(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open %s", path);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) die("cannot size %s", path);
    uint8_t *p = (uint8_t *)malloc((size_t)sz + 1);
    if (!p) die("out of memory");
    if (fread(p, 1, (size_t)sz, f) != (size_t)sz) die("short read %s", path);
    fclose(f);
    p[sz] = 0;
    *n = (size_t)sz;
    return p;
}

/* params-UBO reflection lookup: dword offset of a named scalar uniform, or
 * UINT32_MAX when the kernel never reads it (dead-stripped by the linker) */
static uint32_t unif_dword(const struct m4_pglc_shader *sh, const char *name)
{
    for (uint32_t i = 0; i < sh->num_uniforms; i++)
        if (!strcmp(sh->uniforms[i].name, name))
            return sh->uniforms[i].dword_offset;
    return UINT32_MAX;
}

/* why a kernel is outside the Apple9 compute subset, or NULL when it fits */
static const char *subset_skip(const struct kmeta_kernel *r)
{
    if (r->pointer_count > M4_KUDA_MAX_RESOURCES)
        return "more than 8 SSBO pointers";
    if (r->shared_size != 0)
        return "shared memory (the Apple9 compute subset declines it)";
    if (r->uses_shuffle)
        return "warp shuffle (shared-memory emulation)";
    uint32_t local = r->local_size[0] * r->local_size[1] * r->local_size[2];
    if (!r->local_size[0] || !r->local_size[1] || !r->local_size[2] ||
        local > 1024u)
        return "workgroup over the 1024-thread AGX limit";
    return NULL;
}

/* one-line compile diagnostic for the omit notice */
static void flatten_log(char *dst, size_t dstsz, const char *log)
{
    size_t n = 0;
    for (const char *p = log; *p && n + 1 < dstsz; p++)
        dst[n++] = (*p == '\n' || *p == '\r') ? ' ' : *p;
    while (n && dst[n - 1] == ' ') n--;
    dst[n] = 0;
}

int main(int argc, char **argv)
{
    const char *inpath = NULL, *outpath = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-o") && i + 1 < argc) outpath = argv[++i];
        else if (!inpath) inpath = argv[i];
        else die("unexpected argument %s", argv[i]);
    }
    if (!inpath || !outpath)
        die("usage: kudacc-m4 <sidecar.kmeta> -o <out.m4k>");

    size_t sc_n = 0;
    uint8_t *sc = read_file(inpath, &sc_n);
    /* Fail-closed consumer gate: refuse any sidecar violating the kmeta
     * semantic contract (kmeta_contract.h C01..C15) before compiling it. */
    {
        struct kmeta_contract_report rep;
        if (kmeta_contract_check(sc, sc_n, &rep) != 0) {
            char det[256];
            kmeta_contract_format(&rep, det, sizeof det);
            die("kmeta contract violation: %s", det);
        }
    }
    struct kmeta_header h;
    memcpy(&h, sc, sizeof h);
    const uint8_t *payload = sc + sizeof h +
        (size_t)h.kernel_count * sizeof(struct kmeta_kernel);

    /* Out-of-subset kernels are omitted, so records/blobs are collected first
     * and the image is written compacted at the end (kernel_count = compiled
     * count, not the sidecar count). */
    struct m4_kuda_record *records =
        (struct m4_kuda_record *)calloc(h.kernel_count, sizeof(*records));
    uint8_t **mains = (uint8_t **)calloc(h.kernel_count, sizeof(*mains));
    uint32_t *main_sizes = (uint32_t *)calloc(h.kernel_count, sizeof(*main_sizes));
    uint8_t **launches = (uint8_t **)calloc(h.kernel_count, sizeof(*launches));
    uint32_t *launch_sizes = (uint32_t *)calloc(h.kernel_count, sizeof(*launch_sizes));
    if (!records || !mains || !main_sizes || !launches || !launch_sizes)
        die("out of memory");
    uint32_t ncompiled = 0, nskipped = 0;

    for (uint32_t ki = 0; ki < h.kernel_count; ki++) {
        const struct kmeta_kernel *rp = (const struct kmeta_kernel *)
            (sc + sizeof h + (size_t)ki * sizeof(struct kmeta_kernel));
        struct kmeta_kernel r;
        memcpy(&r, rp, sizeof r);

        const char *skip = subset_skip(&r);
        if (skip) {
            fprintf(stderr, "kudacc-m4: %s: omitted (%s)\n", r.name, skip);
            nskipped++;
            continue;
        }

        char *src = (char *)malloc((size_t)r.glsl_bytes + 1);
        if (!src) die("out of memory");
        memcpy(src, payload + r.glsl_offset, r.glsl_bytes);
        src[r.glsl_bytes] = 0;

        struct m4_pglc_shader sh;
        char log[4096];
        log[0] = 0;
        if (!m4_pglc_compile_compute(src, 320, true, false, &sh, log, sizeof log)) {
            /* private-array derefs / barriers / subgroup ops reach the engine
             * and are rejected with a static reason: omit, never miscompile */
            char det[512];
            flatten_log(det, sizeof det, log[0] ? log : "compile failed");
            fprintf(stderr, "kudacc-m4: %s: omitted (%s)\n", r.name, det);
            nskipped++;
            free(src);
            continue;
        }
        free(src);

        if (sh.profile.abi != AGX_APPLE9_COMPUTE_ABI_DIRECT_BUFFERS)
            die("%s: unexpected compute ABI", r.name);
        if (memcmp(sh.profile.local_size, r.local_size,
                   sizeof r.local_size) != 0)
            die("%s: workgroup shape changed in compilation", r.name);
        if (sh.profile.required_threadgroup_memory_bytes != 0)
            die("%s: backend emitted threadgroup memory", r.name);
        if (sh.profile.resource_binding_count > M4_KUDA_MAX_RESOURCES) {
            fprintf(stderr, "kudacc-m4: %s: omitted (%u package resources "
                    "exceed the 8-slot window)\n", r.name,
                    sh.profile.resource_binding_count);
            nskipped++;
            m4_pglc_shader_free(&sh);
            continue;
        }
        if (sh.uniform_blob_dwords * 4u > 256u) {
            fprintf(stderr, "kudacc-m4: %s: omitted (%u params-UBO dwords "
                    "exceed the 256-byte params page)\n", r.name,
                    sh.uniform_blob_dwords);
            nskipped++;
            m4_pglc_shader_free(&sh);
            continue;
        }
        size_t lsz = m4_blob_launch_size(sh.profile.resource_binding_count);
        if (lsz > M4_KUDA_MAX_LAUNCH) {
            fprintf(stderr, "kudacc-m4: %s: omitted (%zu-byte launch exceeds "
                    "the %u-byte dynamic launch slot)\n", r.name, lsz,
                    M4_KUDA_MAX_LAUNCH);
            nskipped++;
            m4_pglc_shader_free(&sh);
            continue;
        }
        /* every native package argument must resolve: the params UBO to the
         * reserved AGX binding 3, SSBOs to dense pointer bindings with 3
         * skipped (mirrors m4_pglc's remap and the agx dispatch ABI) */
        {
            uint32_t seen = 0;
            for (uint32_t i = 0; i < sh.profile.resource_binding_count; i++) {
                uint8_t b = sh.profile.resource_binding[i];
                if (sh.profile.resource_kind[i] == AGX_APPLE9_COMPUTE_RESOURCE_UBO) {
                    if (b != 3u)
                        die("%s: params UBO at binding %u (expected 3)",
                            r.name, b);
                } else {
                    if (b == 3u || b >= 8u)
                        die("%s: SSBO binding %u collides with the reserved "
                            "params binding", r.name, b);
                    uint32_t ptr = m4_kuda_binding_pointer(b);
                    if (ptr >= r.pointer_count || (seen & (1u << ptr)))
                        die("%s: SSBO binding %u out of range", r.name, b);
                    seen |= 1u << ptr;
                }
            }
        }

        struct m4_kuda_record *rec = &records[ncompiled];
        memset(rec, 0, sizeof *rec);
        snprintf(rec->name, sizeof rec->name, "%s", r.name);
        rec->nparams = r.nparams;
        rec->param_base = KMETA_PARAM_BASE;
        rec->pointer_count = r.pointer_count;
        rec->uniform_dwords = sh.uniform_blob_dwords;
        uint32_t param_offset = 0;
        for (uint32_t pi = 0; pi < r.nparams; pi++) {
            const struct kmeta_param *p = &r.params[pi];
            uint32_t size = p->size;
            param_offset = (param_offset + size - 1u) & ~(size - 1u);
            rec->params[pi].ordinal = p->ordinal;
            rec->params[pi].offset = (uint16_t)param_offset;
            rec->params[pi].size = p->size;
            rec->params[pi].flags =
                (p->flags & KMETA_PARAM_ROWS) ? M4_KUDA_PARAM_ROWS : 0;
            param_offset += size;
            if (p->kind == KMETA_ARG_SCALAR) {
                char nm[24];
                snprintf(nm, sizeof nm, "p%u", p->ordinal);
                uint32_t dw = unif_dword(&sh, nm);
                if (dw != UINT32_MAX) {
                    rec->scalars[rec->scalar_count].ordinal = p->ordinal;
                    rec->scalars[rec->scalar_count].uniform_dword = (uint16_t)dw;
                    rec->scalar_count++;
                }
            }
        }
        rec->param_total = (uint16_t)((param_offset + 3u) & ~3u);
        for (uint32_t p = 0; p < r.pointer_count; p++)
            rec->pointer_ordinals[p] = (uint8_t)r.pointer_ordinals[p];
        rec->rows_per_group = r.rows_per_group;
        rec->grid_stride = r.grid_stride;

        uint32_t nmask = unif_dword(&sh, "u_null_mask");
        if (nmask != UINT32_MAX) {
            rec->null_mask_dword = (uint16_t)nmask;
            rec->null_mask_present = 1;
        }
        uint32_t ngdim = 0, nbdim = 0;
        const char *gn[3] = { "u_gdimx", "u_gdimy", "u_gdimz" };
        const char *bn[3] = { "u_bdimx", "u_bdimy", "u_bdimz" };
        for (int i = 0; i < 3; i++) {
            uint32_t dw = unif_dword(&sh, gn[i]);
            rec->gdim_dwords[i] = (dw == UINT32_MAX) ?
                M4_KUDA_NO_DWORD : (uint16_t)dw;
            if (dw != UINT32_MAX) ngdim++;
            dw = unif_dword(&sh, bn[i]);
            rec->bdim_dwords[i] = (dw == UINT32_MAX) ?
                M4_KUDA_NO_DWORD : (uint16_t)dw;
            if (dw != UINT32_MAX) nbdim++;
        }
        memcpy(rec->local_size, sh.profile.local_size, sizeof rec->local_size);
        rec->resource_count = sh.profile.resource_binding_count;
        for (uint32_t i = 0; i < sh.profile.resource_binding_count; i++) {
            rec->resource_binding[i] = sh.profile.resource_binding[i];
            rec->resource_kind[i] =
                sh.profile.resource_kind[i] == AGX_APPLE9_COMPUTE_RESOURCE_UBO ?
                M4_KUDA_RESOURCE_UBO : M4_KUDA_RESOURCE_SSBO;
        }
        rec->read_mask = sh.profile.resource_read_mask;
        rec->write_mask = sh.profile.resource_write_mask;
        rec->scratch_size = sh.profile.scratch_size;
        rec->entry_offset = 0;   /* assigned by agx_shader_register */

        /* Every reflected uniform must be accounted for: a scalar param, the
         * null mask, or a gridDim/blockDim component the launcher packs. */
        if (sh.num_uniforms !=
                rec->scalar_count + rec->null_mask_present + ngdim + nbdim)
            die("%s: unexpected uniform reflection (%u bindings, %u scalars, "
                "%u null_mask, %u gridDim, %u blockDim)", r.name,
                sh.num_uniforms, rec->scalar_count,
                rec->null_mask_present, ngdim, nbdim);

        size_t launch_n = 0;
        uint8_t *launch = m4_blob_launch(sh.profile.resource_binding_count,
                                         0, sh.profile.atomic_frame_size,
                                         &launch_n);
        if (!launch || launch_n != lsz)
            die("%s: launch synthesis failed", r.name);
        /* The image carries the per-thread main followed by the minimal
         * reference preamble. The runtime copies the whole payload to a
         * 64B-aligned code slot: the entry block targets the main at offset
         * 0, and the launch's trailing branch targets the preamble at
         * code_entry. Without the preamble the branch would point the
         * firmware's preamble phase at the per-thread main, which reads
         * thread IDs invalid in that phase and never retires. */
        if (sh.main_size < 4u ||
            memcmp(sh.binary + sh.main_offset + sh.main_size - 4u,
                   "\x0e\x00\x00\x00", 4) != 0)
            die("%s: main does not end in STOP", r.name);
        size_t pre_n = 0;
        uint8_t *pre = m4_blob_preamble(sh.profile.resource_binding_count,
                                        &pre_n);
        if (!pre || pre_n != M4_BLOB_PREAMBLE_BYTES)
            die("%s: preamble synthesis failed", r.name);
        uint8_t *mainbody = (uint8_t *)malloc(sh.main_size + pre_n);
        if (!mainbody) die("out of memory");
        memcpy(mainbody, sh.binary + sh.main_offset, sh.main_size);
        memcpy(mainbody + sh.main_size, pre, pre_n);
        free(pre);
        rec->code_entry = sh.main_size;   /* preamble offset within payload */
        mains[ncompiled] = mainbody;
        main_sizes[ncompiled] = sh.main_size + (uint32_t)pre_n;
        launches[ncompiled] = launch;
        launch_sizes[ncompiled] = (uint32_t)launch_n;
        ncompiled++;

        printf("%-24s main %6uB (+%uB preamble), launch %3zuB, %u res, %u unif, local %ux%ux%u",
               rec->name, sh.main_size, M4_BLOB_PREAMBLE_BYTES, launch_n,
               rec->resource_count, rec->uniform_dwords,
               rec->local_size[0], rec->local_size[1], rec->local_size[2]);
        if (rec->scratch_size)
            printf(", scratch %uB/thread", rec->scratch_size);
        if (rec->rows_per_group)
            printf(", %u rows/group", rec->rows_per_group);
        printf("\n");

        m4_pglc_shader_free(&sh);
    }

    if (ncompiled == 0)
        die("no Apple9-compatible kernels in sidecar");

    FILE *out = fopen(outpath, "wb");
    if (!out) die("cannot create %s", outpath);
    struct m4_kuda_header header;
    memset(&header, 0, sizeof header);
    header.magic = M4_KUDA_MAGIC;
    header.version = M4_KUDA_VERSION;
    header.header_bytes = sizeof header;
    header.kernel_count = ncompiled;
    uint32_t offset = sizeof header + ncompiled * sizeof(*records);
    /* each payload starts 8-byte aligned; total_bytes is the exact end of the
       last payload (no trailing padding is written) */
    for (uint32_t i = 0; i < ncompiled; i++) {
        offset = (offset + 7u) & ~7u;
        records[i].main_offset = offset;
        records[i].main_bytes = main_sizes[i];
        offset += main_sizes[i];
        offset = (offset + 7u) & ~7u;
        records[i].launch_offset = offset;
        records[i].launch_bytes = launch_sizes[i];
        offset += launch_sizes[i];
    }
    header.total_bytes = offset;
    int ok = fwrite(&header, 1, sizeof header, out) == sizeof header &&
             fwrite(records, sizeof(*records), ncompiled, out) == ncompiled;
    uint32_t pos = sizeof header + ncompiled * sizeof(*records);
    for (uint32_t i = 0; i < ncompiled && ok; i++) {
        while (pos < records[i].main_offset) {
            ok &= fputc(0, out) != EOF;
            pos++;
        }
        ok &= fwrite(mains[i], 1, main_sizes[i], out) == main_sizes[i];
        pos += main_sizes[i];
        while (pos < records[i].launch_offset) {
            ok &= fputc(0, out) != EOF;
            pos++;
        }
        ok &= fwrite(launches[i], 1, launch_sizes[i], out) == launch_sizes[i];
        pos += launch_sizes[i];
    }
    ok &= fclose(out) == 0;
    for (uint32_t i = 0; i < ncompiled; i++) {
        free(mains[i]);
        free(launches[i]);
    }
    free(records);
    free(mains);
    free(main_sizes);
    free(launches);
    free(launch_sizes);
    free(sc);
    if (!ok) {
        remove(outpath);
        die("output finalize failed");
    }
    printf("%s: %u kernels (%u omitted), %u bytes\n", outpath, ncompiled,
           nskipped, offset);
    return 0;
}