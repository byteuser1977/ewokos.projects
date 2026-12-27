/*
 * kudacc-v3d - kudacc backend executable: kmeta sidecar -> V3D 7.1 v3d image.
 *
 * Compiles each kernel's embedded GLSL ES 3.10 compute shader through the
 * shared pglcompiler frontend + the VideoCore VII v3dcompiler (NIR->QPU)
 * backend via pglc_compile_compute_raw, then packs all kernels into one v3d
 * image (v3d_kuda_header + records + compute-only g2d_pgl_program_blob_t
 * payloads) that the raspi5 kuda module loader + libkuda consume through the
 * g2d CL transport (CL_PROGRAM / CL_DISPATCH).
 *
 * Parameter placement mirrors the Adreno backend (backends/qc/main.c):
 *   pointer arg -> SSBO binding in pointer-ordinal order (dense 0..n-1, the
 *                  codegen's declared layout(binding)); v3d_pglc.cpp remaps
 *                  the QUNIFORM_SSBO_OFFSET slots to declared bindings and
 *                  vc_cl binds args[i] to ssbo_iova[i], so the launcher binds
 *                  buffers in pointer_ordinals[] order.
 *   scalar arg  -> default-block uniform "p<ordinal>", reflected to a dword
 *                  offset in the per-launch uniform blob (rec.scalars[]).
 *   param window at param_base 0x160 holds every argument by ordinal so the
 *                  core can pack args (kuda_launch_cfg.params) exactly as the
 *                  cubin path does; rec.params[] records offset/size.
 *
 * gridDim/blockDim: unlike kudacc-nv/qc there is NO NIR rewrite here.  The
 * V3D CSD QUNIFORM interpreter has no num-workgroups / workgroup-size slot
 * (v3d_3d.c expand_uniforms), so u_gdim{xyz} / u_bdim{xyz} stay ordinary
 * uniforms: the record carries their reflected dword offsets and the raspi5
 * launcher packs the reshaped dispatch grid / baked local_size per launch.
 *
 * V3D subset gate: the CL route carries up to 8 SSBO bases (uniforms), no
 * shared memory (the daemon declines cs_shared_size != 0) and a 256-thread
 * workgroup limit.  Kernels outside it (shared/barriers/shuffle emulation,
 * >8 pointers, >256 threads) are OMITTED from the image with an explicit
 * notice - never silently miscompiled; consumers guard the NULL function
 * handle.  This is a compile-time subset, not a CPU downgrade: every emitted
 * kernel runs on the GPU.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#include "kmeta.h"
#include "kmeta_contract.h"
#include "pglcompiler.h"
#include "v3d_backend.h"
#include "v3d_pglc.h"
#include <g2dclient/g2dclient.h>
#include "v3d_kuda_image.h"

/* v3d_3d.h V3D_3D_PROG_MAX_UNIF: uniform-stream words per compiled stage.
 * (The 256-dword V3D_3D_JOB_MAX_UNIF caps the dispatch-time scalar blob,
 * which is the record's uniform_dwords, bounded by G2D_CL_BATCH_UNIFORMS.) */
#define V3D_PROG_MAX_UNIF 16384u
/* the launcher's uniform window: one CL_BATCH entry's inline unif[] */
#define V3D_UNIFORM_DWORDS G2D_CL_BATCH_UNIFORMS

static void die(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "kudacc-v3d: ");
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

/* uniform reflection lookup: dword offset of a named scalar uniform, or
 * UINT32_MAX when the kernel never reads it (dead-stripped by the linker) */
static uint32_t unif_dword(const struct pglc_stage *st, const char *name)
{
    for (uint32_t i = 0; i < st->num_uniform_bindings; i++)
        if (!strcmp(st->uniform_bindings[i].name, name))
            return st->uniform_bindings[i].dword_offset;
    return UINT32_MAX;
}

/* why a kernel is outside the V3D CL subset, or NULL when it fits */
static const char *subset_skip(const struct kmeta_kernel *r)
{
    if (r->pointer_count > V3D_KUDA_MAX_SSBO)
        return "more than 8 SSBO pointers";
    if (r->shared_size != 0)
        return "shared memory (the CSD CL route declines it)";
    if (r->uses_shuffle)
        return "warp shuffle (shared-memory emulation)";
    uint32_t local = r->local_size[0] * r->local_size[1] * r->local_size[2];
    if (!r->local_size[0] || !r->local_size[1] || !r->local_size[2] ||
        local > 256u)
        return "workgroup over the 256-thread CSD limit";
    return NULL;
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
        die("usage: kudacc-v3d <sidecar.kmeta> -o <out.v3d>");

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
    struct v3d_kuda_record *records =
        (struct v3d_kuda_record *)calloc(h.kernel_count, sizeof(*records));
    uint8_t **blobs = (uint8_t **)calloc(h.kernel_count, sizeof(*blobs));
    uint32_t *blob_sizes = (uint32_t *)calloc(h.kernel_count, sizeof(*blob_sizes));
    if (!records || !blobs || !blob_sizes) die("out of memory");
    uint32_t ncompiled = 0, nskipped = 0;

    pglc_set_version(V3D_KUDA_ARCH);

    for (uint32_t ki = 0; ki < h.kernel_count; ki++) {
        const struct kmeta_kernel *rp = (const struct kmeta_kernel *)
            (sc + sizeof h + (size_t)ki * sizeof(struct kmeta_kernel));
        struct kmeta_kernel r;
        memcpy(&r, rp, sizeof r);

        const char *skip = subset_skip(&r);
        if (skip) {
            fprintf(stderr, "kudacc-v3d: %s: omitted (%s)\n", r.name, skip);
            nskipped++;
            continue;
        }

        char *src = (char *)malloc((size_t)r.glsl_bytes + 1);
        if (!src) die("out of memory");
        memcpy(src, payload + r.glsl_offset, r.glsl_bytes);
        src[r.glsl_bytes] = 0;

        struct pglc_program prog;
        if (!pglc_compile_compute_raw(src, &prog))
            die("%s: %s", r.name, prog.log);
        struct pglc_stage *st = &prog.stage[PGLC_STAGE_COMPUTE];
        const struct v3d_pglc_stage *vb =
            (const struct v3d_pglc_stage *)st->backend;
        if (!vb || st->code_words == 0)
            die("%s: no compute QPU", r.name);
        if (vb->shared_size != 0)
            die("%s: backend emitted shared memory", r.name);
        if (vb->num_uniforms > V3D_PROG_MAX_UNIF)
            die("%s: %u QPU uniforms exceed the CSD program limit", r.name,
                vb->num_uniforms);
        if (st->uniform_blob_dwords > V3D_UNIFORM_DWORDS)
            die("%s: %u uniform dwords exceed the launch window", r.name,
                st->uniform_blob_dwords);
        if (memcmp(st->local_size, r.local_size, sizeof r.local_size) != 0)
            die("%s: workgroup shape changed in compilation", r.name);

        /* Every QUNIFORM_SSBO_OFFSET slot must resolve inside the launcher's
         * args[] table (v3d_pglc.cpp already remapped block index -> declared
         * binding; codegen declares them dense 0..pointer_count-1). */
        uint32_t ssbo_off = v3d_be_quniform_ssbo_offset();
        for (uint32_t i = 0; i < vb->num_uniforms; i++)
            if (vb->uniform_contents[i] == ssbo_off &&
                vb->uniform_data[i] >= r.pointer_count)
                die("%s: SSBO binding %u out of range", r.name,
                    vb->uniform_data[i]);

        /* Build the record from kfe metadata + uniform reflection (the qc
         * backend's build_one, with gdim/bdim kept as launcher-packed
         * uniforms instead of NIR rewrites). */
        struct v3d_kuda_record *rec = &records[ncompiled];
        memset(rec, 0, sizeof *rec);
        snprintf(rec->name, sizeof rec->name, "%s", r.name);
        rec->nparams = r.nparams;
        rec->param_base = KMETA_PARAM_BASE;
        rec->pointer_count = r.pointer_count;
        rec->uniform_dwords = st->uniform_blob_dwords;
        uint32_t param_offset = 0;
        for (uint32_t pi = 0; pi < r.nparams; pi++) {
            const struct kmeta_param *p = &r.params[pi];
            uint32_t size = p->size;
            param_offset = (param_offset + size - 1u) & ~(size - 1u);
            rec->params[pi].ordinal = p->ordinal;
            rec->params[pi].offset = (uint16_t)param_offset;
            rec->params[pi].size = p->size;
            rec->params[pi].flags =
                (p->flags & KMETA_PARAM_ROWS) ? V3D_KUDA_PARAM_ROWS : 0;
            param_offset += size;
            if (p->kind == KMETA_ARG_SCALAR) {
                char nm[24];
                snprintf(nm, sizeof nm, "p%u", p->ordinal);
                uint32_t dw = unif_dword(st, nm);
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

        uint32_t nmask = unif_dword(st, "u_null_mask");
        if (nmask != UINT32_MAX) {
            rec->null_mask_dword = (uint16_t)nmask;
            rec->null_mask_present = 1;
        }
        uint32_t ngdim = 0, nbdim = 0;
        const char *gn[3] = { "u_gdimx", "u_gdimy", "u_gdimz" };
        const char *bn[3] = { "u_bdimx", "u_bdimy", "u_bdimz" };
        for (int i = 0; i < 3; i++) {
            uint32_t dw = unif_dword(st, gn[i]);
            rec->gdim_dwords[i] = (dw == UINT32_MAX) ?
                V3D_KUDA_NO_DWORD : (uint16_t)dw;
            if (dw != UINT32_MAX) ngdim++;
            dw = unif_dword(st, bn[i]);
            rec->bdim_dwords[i] = (dw == UINT32_MAX) ?
                V3D_KUDA_NO_DWORD : (uint16_t)dw;
            if (dw != UINT32_MAX) nbdim++;
        }
        memcpy(rec->local_size, st->local_size, sizeof rec->local_size);
        rec->shared_size = 0;
        rec->spill_size = vb->spill_size;

        /* Every reflected uniform must be accounted for: a scalar param, the
         * null mask, or a gridDim/blockDim component the launcher packs. */
        if (st->num_uniform_bindings !=
                rec->scalar_count + rec->null_mask_present + ngdim + nbdim)
            die("%s: unexpected uniform reflection (%u bindings, %u scalars, "
                "%u null_mask, %u gridDim, %u blockDim)", r.name,
                st->num_uniform_bindings, rec->scalar_count,
                rec->null_mask_present, ngdim, nbdim);

        uint32_t blob_bytes = pglc_program_serialize(&prog, NULL, NULL, NULL, 0);
        uint8_t *blob = blob_bytes ? (uint8_t *)malloc(blob_bytes) : NULL;
        if (!blob || pglc_program_serialize(&prog, NULL, NULL, blob,
                                            blob_bytes) != blob_bytes)
            die("%s: serialization failed", r.name);

        const g2d_pgl_program_blob_t *bh = (const g2d_pgl_program_blob_t *)blob;
        if (bh->magic != G2D_PGL_PROGRAM_MAGIC ||
            bh->version != G2D_PGL_PROGRAM_VERSION ||
            blob_bytes != sizeof(*bh) + bh->payload_bytes ||
            bh->vs_qpu_words || bh->fs_qpu_words || bh->coord_qpu_words ||
            bh->cs2_qpu_words || bh->cs_qpu_words == 0 ||
            bh->cs_is_geom != 0 || bh->cs_shared_size != 0 ||
            bh->payload_bytes != (bh->cs_qpu_words +
                                  bh->cs_num_uniforms * 2u) * 4u ||
            memcmp(bh->cs_local_size, rec->local_size,
                   sizeof(rec->local_size)) != 0)
            die("%s: incompatible kernel reflection", r.name);

        blobs[ncompiled] = blob;
        blob_sizes[ncompiled] = blob_bytes;
        ncompiled++;

        printf("%-24s %6u bytes, %u SSBO, %u uniforms, local %ux%ux%u",
               rec->name, blob_bytes, rec->pointer_count, rec->uniform_dwords,
               rec->local_size[0], rec->local_size[1], rec->local_size[2]);
        if (rec->spill_size)
            printf(", spill %uB/thread", rec->spill_size);
        if (rec->rows_per_group)
            printf(", %u rows/group", rec->rows_per_group);
        printf("\n");

        pglc_program_free(&prog);
        free(src);
    }

    if (ncompiled == 0)
        die("no V3D-compatible kernels in sidecar");

    FILE *out = fopen(outpath, "wb");
    if (!out) die("cannot create %s", outpath);
    struct v3d_kuda_header header;
    memset(&header, 0, sizeof header);
    header.magic = V3D_KUDA_MAGIC;
    header.version = V3D_KUDA_VERSION;
    header.header_bytes = sizeof header;
    header.kernel_count = ncompiled;
    uint32_t offset = sizeof header + ncompiled * sizeof(*records);
    /* each blob payload starts 8-byte aligned; total_bytes is the exact end
       of the last blob (no trailing padding is written) */
    for (uint32_t i = 0; i < ncompiled; i++) {
        offset = (offset + 7u) & ~7u;
        records[i].blob_offset = offset;
        records[i].blob_bytes = blob_sizes[i];
        offset += blob_sizes[i];
    }
    header.total_bytes = offset;
    int ok = fwrite(&header, 1, sizeof header, out) == sizeof header &&
             fwrite(records, sizeof(*records), ncompiled, out) == ncompiled;
    uint32_t pos = sizeof header + ncompiled * sizeof(*records);
    for (uint32_t i = 0; i < ncompiled && ok; i++) {
        while (pos < records[i].blob_offset) {
            ok &= fputc(0, out) != EOF;
            pos++;
        }
        ok &= fwrite(blobs[i], 1, blob_sizes[i], out) == blob_sizes[i];
        pos += blob_sizes[i];
    }
    ok &= fclose(out) == 0;
    for (uint32_t i = 0; i < ncompiled; i++)
        free(blobs[i]);
    free(records);
    free(blobs);
    free(blob_sizes);
    free(sc);
    if (!ok) {
        remove(outpath);
        die("output finalize failed");
    }
    printf("%s: %u kernels (%u omitted), %u bytes\n", outpath, ncompiled,
           nskipped, offset);
    return 0;
}