/*
 * gpu_device.c - the raspi5 GPU device back-end (vk_backend_gpu) for machines
 * whose bsp exposes a V3D compute path.  It is the structural twin of OpenCL's
 * src/gpu/gpu_device.c and reuses the exact same on-device route:
 *
 *   1. transpile the pipeline's GLCompute SPIR-V entry to a GLSL ES 3.10 compute
 *      shader (spirv_to_glsl.c) covering the GPU subset;
 *   2. compile + link it with the on-device mesa backend
 *      (pglc_compile_compute_raw) and copy the uniform reflection;
 *   3. serialize the compute stage into the daemon's wire blob
 *      (pglc_program_serialize) and upload it once (vk_program_upload), so the
 *      QPU is never re-sent per dispatch;
 *   4. at vkCmdDispatch, gather the bound storage buffers as SSBO canvases in
 *      the flattened binding order the transpiler emitted and run one grid
 *      (vk_kernel_dispatch over the g2dd CL verbs -> bsp_cl -> vc_cl -> V3D CSD).
 *
 * Compilation is deferred to the first dispatch and cached on the pipeline's
 * backend_data, so a pipeline whose shader is outside the GPU subset still
 * creates successfully and simply runs on the CPU.  The compiled result is ALSO
 * persisted across launches (gpu_cache.c), keyed on the generated GLSL, so a
 * relaunch re-uploads the previous blob instead of re-running the mesa compile.
 *
 * Everything outside the GPU subset is DECLINED, never mis-compiled: a declined
 * dispatch (an unsupported construct, a compiler rejection, an unresolvable
 * binding, or a negative daemon result) runs transparently on the CPU back-end,
 * so registering the GPU device can only ever add speed, never change results.
 *
 * Graphics draws take the same route through a generated two-pass geometry
 * rasterizer: on the first draw gpu_prepare_gfx() feeds the pipeline's VS (+FS)
 * to spirv_to_geom_kernels(), which emits TWO GLSL ES 3.10 compute kernels (pass
 * 1 vertex-transform -> vout, pass 2 raster -> fb) that reproduce cpu_raster.c
 * pixel-exactly, compiles both on-device, serializes them into one geom blob
 * (geom_kind 5) and uploads it.  gpu_draw() then gates the draw against the
 * supported subset, gathers the vertex-attribute float stream + FS samplers,
 * packs the per-draw uniform blob and dispatches through vk_gfx_draw.
 *
 * Everything outside that subset is DECLINED, never mis-rendered: a construct
 * the transpiler cannot express, an unsupported pipeline/draw state (non
 * TRIANGLE_LIST, blend, a depth func other than LESS+write, a non-float vertex
 * format, an indexed draw whose VS reads gl_VertexID, ...), an unresolvable
 * binding, or a negative daemon result all fall back to cpu_draw.  Registering
 * the GPU device therefore can only ever add speed, never change pixels.
 *
 * Workgroup model: the transpiler bakes the shader's LocalSize into the GLSL and
 * this file dispatches gx x gy x gz work-groups of local_size[0] items.  Only a
 * 1-D local shape (local_size = (N,1,1), N in 1..256) is offloaded -- that is
 * the shape the V3D CSD 1-D workgroup dispatch models exactly (gl_GlobalInvoca-
 * tionID = wgID*(N,1,1) + (lid,0,0)); any other shape declines to the CPU.
 */
#include "internal.h"
#include "cpu/cpu_priv.h"
#include "spirv.h"
#include "spirv_to_glsl.h"
#include "vkclient.h"
#include "gpu_cache.h"

#include <pglcompiler.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdarg.h>

/* Per-pipeline GPU state, hung off pipeline->backend_data.  Lazily built on the
 * first dispatch; a declined pipeline keeps cpu_fallback set and the CPU back-end
 * runs every launch. */
typedef struct gpu_pipeline {
    int      prepared;       /* 1: gpu_prepare has run (success or decline)   */
    int      cpu_fallback;   /* 1: run this pipeline on the CPU device        */
    int32_t  handle;         /* uploaded program handle (< 0 = none)          */
    spirv_glsl_info info;    /* transpiled binding map + baked local_size     */
    uint32_t unif_dwords;    /* span of the per-dispatch uniform blob         */
    struct pglc_uniform_binding *bindings;  /* copied uniform reflection      */
    uint32_t nbindings;

    /* ---- graphics (two-pass geom rasterizer, geom_kind 5) ----
     * A graphics pipeline compiles TWO compute kernels (pass 1 xform -> vout,
     * pass 2 raster -> fb) generated from its VS/FS by spirv_to_geom_kernels(),
     * serialized into ONE blob whose per-draw uniform region is the concatenation
     * [xform | raster] split at xf_dwords.  glayout carries the attribute/varying
     * stream layout and the FS sampler (set,binding) list the draw resolves. */
    int                 gfx;          /* 1: prepared as a graphics pipeline    */
    int                 gfx_tried;    /* 1: gpu_build_geom already ran         */
    uint32_t            geom_kind;    /* blob geom_kind (6 = Apple9 ordered)    */
    spirv_geom_layout   glayout;
    uint32_t            xf_dwords;    /* xform (cs2) uniform region = split     */
    uint32_t            rs_dwords;    /* raster (cs) uniform region             */
    struct pglc_uniform_binding *xf_bindings;   /* xform uniform reflection     */
    uint32_t            nxf_bindings;
    struct pglc_uniform_binding *rs_bindings;   /* raster uniform reflection    */
    uint32_t            nrs_bindings;

    /* ---- fullscreen (pixel-parallel compute, geom_kind 0) ----
     * The portablegl twin of a shadertoy-style pass: when the FS output is a pure
     * function of gl_FragCoord.xy (spirv_fullscreen_gate) AND the draw provably
     * rasterises every pixel of the render target, the whole draw collapses to
     * ONE compute kernel with one invocation per pixel.  Built independently of
     * the geom pair so a pipeline may try the fullscreen route first and still
     * fall back to the two-pass rasterizer when it declines. */
    int                 fs_tried;     /* 1: gpu_build_fs already ran            */
    int                 fs_ok;        /* 1: fs_handle is a live daemon program  */
    int32_t             fs_handle;
    uint32_t            fs_dwords;    /* the single kernel's uniform region     */
    struct pglc_uniform_binding *fs_bindings;
    uint32_t            nfs_bindings;
    spirv_geom_layout   fslayout;     /* sampler list + flattened members       */

    int                 gate_checked; /* spirv_fullscreen_gate verdict latched  */
    int                 gate_usable;

    /* Coverage verdict, cached on a hash of everything the vertex positions
     * depend on (see gfx_fs_cov_key).  cov_valid == 0 means "not computed yet
     * for this key" and forces a recompute; a key change invalidates it. */
    int                 cov_valid;
    int                 cov_ok;
    uint64_t            cov_key;
} gpu_pipeline;

/* ---- device probe -------------------------------------------------------- */

/* Non-zero when a g2d daemon with a supported compute GPU is reachable.  Also
 * latches the on-device compiler's codegen target to the live silicon (the
 * version is cached, so this is cheap on every call).  runtime.c calls this once
 * at physical-device enumeration to decide whether the GPU back-end is offered. */
int vk_gpu_probe(void)
{
    return vkclient_gpu_version() != 0u;
}

/* Physical-device identification for vkinfo.  The transport is shared, but the
 * compiler/backend and silicon are machine-specific; do not label Adreno as V3D. */
const char *vk_gpu_name(void)
{
    uint32_t v = vkclient_gpu_version();
    if (v == 690u) return "EwokOS GPU (Adreno 690)";
    if (v == 1151u) return "EwokOS GPU (Radeon 8060S)";
    if (v == 1210u) return "EwokOS GPU (GB10)";
    if (v == 8132u) return "EwokOS GPU (Apple M4 AGX)";
    return "EwokOS GPU (V3D)";
}

/* ---- SSBO resolution ----------------------------------------------------- */

/* Resolve one storage-buffer descriptor write to its host store.  Mirrors the
 * CPU back-end's resolve_binding for the STORAGE_BUFFER case only.  Returns 0 on
 * success, -1 when the (set,binding) is not written or cannot be resolved to a
 * host pointer (which declines the dispatch to the CPU rather than mis-binding). */
static int gpu_find_ssbo(const vk_draw_ctx *dc, uint32_t set, uint32_t binding,
                         void **host, size_t *size, int *shm)
{
    uint32_t s, i;
    *shm = 0;
    for (s = 0; s < dc->set_count; s++) {
        const vk_descriptor_set *ds = dc->sets[s];
        uint32_t set_index = dc->first_set + s;
        if (!ds || set_index != set)
            continue;
        for (i = 0; i < ds->num_bindings; i++) {
            const vk_descriptor_binding *b = &ds->bindings[i];
            void *base;
            if (b->binding != binding)
                continue;
            if (b->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || !b->buffer)
                return -1;
            base = vk_buffer_ptr(b->buffer);
            if (!base)
                return -1;
            *host = (char *)base + b->offset;
            *size = (size_t)(b->range == VK_WHOLE_SIZE
                                 ? (b->buffer->size - b->offset) : b->range);
            /* The daemon's SSBO address is the segment base.  A zero-offset
             * binding can use that segment directly; suballocations retain the
             * staging path because g2d_canvas_t has no byte-offset field. */
            if (b->buffer->mem->gfx_shm > 0 &&
                b->buffer->offset == 0 && b->offset == 0)
                *shm = b->buffer->mem->gfx_shm;
            return 0;
        }
    }
    return -1;
}

/* ---- lazy per-pipeline prepare ------------------------------------------- */

/* Allocate (once) the per-pipeline GPU state hung off pipeline->backend_data.
 * Both the compute prepare and the two graphics prepares share one object, so a
 * pipeline that tries the fullscreen route and then falls back to the two-pass
 * rasterizer keeps BOTH compiled programs instead of one clobbering the other. */
static gpu_pipeline *gpu_pipeline_get(vk_pipeline *p)
{
    gpu_pipeline *gp;

    if (p->backend_data)
        return (gpu_pipeline *)p->backend_data;
    gp = (gpu_pipeline *)calloc(1, sizeof(*gp));
    if (!gp)
        return NULL;
    gp->handle    = -1;
    gp->fs_handle = -1;
    p->backend_data = gp;
    return gp;
}

/* Transpile + compile + serialize + upload the pipeline's compute entry once.
 * Any decline sets cpu_fallback and STILL returns a valid gpu_pipeline, so the
 * dispatch transparently replays on the CPU back-end. */
static gpu_pipeline *gpu_prepare(vk_pipeline *p)
{
    gpu_pipeline *gp;
    const spirv_module *mod = NULL;
    const spirv_entry *e;
    char *glsl, err[256];
    struct pglc_program res;
    struct pglc_blob_opts opts;
    struct pglc_stage *cs;
    vk_gpu_cache_rec *rec;
    uint32_t blobsz, gpu_ver;
    uint64_t key;
    void *blob;
    int32_t handle;

    gp = gpu_pipeline_get(p);
    if (!gp)
        return NULL;
    if (gp->prepared)
        return gp;   /* compute prepare already ran (or declined) for this pipeline */

#define GPU_DECLINE() do { gp->cpu_fallback = 1; gp->prepared = 1; return gp; } while (0)

    e = cpu_find_compute(p, &mod);
    if (!e || !mod) {
        fprintf(stderr, "vulkan-gpu: prepare decline: no GLCompute entry/module\n");
        GPU_DECLINE();
    }

    /* 1. transpile to GLSL ES 3.10 compute (NULL => outside the GPU subset). */
    glsl = spirv_to_glsl((spirv_module *)mod, e, &gp->info, err, sizeof(err));
    if (!glsl) {
        fprintf(stderr, "vulkan-gpu: '%s' transpile DECLINED: %.200s\n",
                e->name, err[0] ? err : "(no reason)");
        GPU_DECLINE();
    }

    /* V3D CSD only maps a 1-D local shape; the M4 AGX (8132) runs the baked
     * 2-D/3-D workgroup shape natively.  The lane product rides the
     * transport's wg_size cap (256) on every backend. */
    gpu_ver = vkclient_gpu_version();
    {
        uint32_t ls0 = gp->info.local_size[0];
        uint32_t ls1 = gp->info.local_size[1];
        uint32_t ls2 = gp->info.local_size[2];
        uint32_t lanes = ls0 * ls1 * ls2;
        int shape_ok = (gpu_ver == 8132u)
            ? (lanes != 0u && lanes <= 256u)
            : (ls1 == 1u && ls2 == 1u && ls0 != 0u && ls0 <= 256u);
        if (!shape_ok) {
            fprintf(stderr, "vulkan-gpu: '%s' local shape (%u,%u,%u) not offloadable\n",
                    e->name, ls0, ls1, ls2);
            free(glsl);
            GPU_DECLINE();
        }
    }

    /* 1b. disk cache.  A previous launch already compiled this exact generated
     *     GLSL for this silicon, so its serialized blob can go straight to the
     *     daemon.  The transpile above still ran - the generated text IS the
     *     key, which is what makes the record self-invalidating when the
     *     transpiler changes - but the mesa compile and the serialize, which
     *     dominate the prepare, are skipped.  A record whose blob the daemon
     *     rejects (a wire-format change that did not bump the backend's
     *     pglc_blob_format_version()) is discarded rather than fatal: control
     *     falls through to the real compile below, whose store overwrites it. */
    key = vk_gpu_cache_key(glsl, NULL);
    rec = vk_gpu_cache_load(gpu_ver, VK_GPU_CACHE_COMPUTE, key);
    if (rec) {
        handle = vk_program_upload(rec->blob, rec->blob_size);
        if (handle >= 0) {
            gp->info        = rec->info;
            gp->unif_dwords = rec->a_dwords;
            gp->bindings    = rec->a_bindings;   /* stolen from the record */
            rec->a_bindings = NULL;
            gp->nbindings   = rec->a_nbindings;
            vk_gpu_cache_rec_free(rec);
            free(glsl);
            gp->handle   = handle;
            gp->prepared = 1;
            return gp;
        }
        fprintf(stderr, "vulkan-gpu: '%s' cached blob UPLOAD failed (handle=%d): recompiling\n",
                e->name, (int)handle);
        vk_gpu_cache_rec_free(rec);
    }

    /* 2. compile + link with the on-device mesa backend. */
    memset(&res, 0, sizeof(res));
    {
        bool ok = pglc_compile_compute_raw(glsl, &res);
        if (!ok || !res.success ||
            res.stage[PGLC_STAGE_COMPUTE].code_words == 0) {
            const char *gs = glsl;
            int gln = 1;
            fprintf(stderr, "vulkan-gpu: '%s' pglc compile FAILED (ok=%d success=%d words=%u): %.400s\n",
                    e->name, (int)ok, (int)res.success,
                    res.stage[PGLC_STAGE_COMPUTE].code_words,
                    res.log[0] ? res.log : "(no log)");
            fprintf(stderr, "---- generated GLSL for '%s' ----\n", e->name);
            while (gs && *gs) {
                const char *nl = strchr(gs, '\n');
                fprintf(stderr, "%3d: %.*s\n", gln++,
                        nl ? (int)(nl - gs) : (int)strlen(gs), gs);
                if (!nl) break;
                gs = nl + 1;
            }
            fprintf(stderr, "---- end GLSL ----\n");
            free(glsl);
            pglc_program_free(&res);
            GPU_DECLINE();
        }
    }
    free(glsl);

    /* copy the uniform reflection (name -> blob dword offset) for dispatch. */
    cs = &res.stage[PGLC_STAGE_COMPUTE];
    gp->unif_dwords = cs->uniform_blob_dwords;
    gp->nbindings   = cs->num_uniform_bindings;
    if (gp->nbindings && cs->uniform_bindings) {
        size_t nb = (size_t)gp->nbindings * sizeof(struct pglc_uniform_binding);
        gp->bindings = (struct pglc_uniform_binding *)malloc(nb);
        if (!gp->bindings) {
            pglc_program_free(&res);
            gp->nbindings = 0;
            GPU_DECLINE();
        }
        memcpy(gp->bindings, cs->uniform_bindings, nb);
    }

    /* 3. serialize the compute stage into the daemon's wire blob (size query,
     *    then fill) and upload it once. */
    memset(&opts, 0, sizeof(opts));
    opts.geom_kind = 0;   /* plain compute program (no geometry-raster kind) */
    opts.geom_tpw  = 0;
    blobsz = pglc_program_serialize(&res, NULL, &opts, NULL, 0);
    if (blobsz == 0) {
        fprintf(stderr, "vulkan-gpu: '%s' serialize size query returned 0\n", e->name);
        pglc_program_free(&res);
        GPU_DECLINE();
    }
    blob = malloc(blobsz);
    if (!blob) {
        fprintf(stderr, "vulkan-gpu: '%s' oom allocating %u byte blob\n", e->name, blobsz);
        pglc_program_free(&res);
        GPU_DECLINE();
    }
    if (pglc_program_serialize(&res, NULL, &opts, blob, blobsz) == 0) {
        fprintf(stderr, "vulkan-gpu: '%s' serialize fill failed\n", e->name);
        free(blob);
        pglc_program_free(&res);
        GPU_DECLINE();
    }

    handle = vk_program_upload(blob, blobsz);
    /* Persist only a blob the daemon actually accepted: caching one it rejected
     * would make every later launch replay the rejection. */
    if (handle >= 0)
        vk_gpu_cache_store_compute(gpu_ver, key, &gp->info, gp->unif_dwords,
                                   gp->bindings, gp->nbindings, blob, blobsz);
    free(blob);
    pglc_program_free(&res);

    if (handle < 0) {
        fprintf(stderr, "vulkan-gpu: '%s' UPLOAD failed (handle=%d blobsz=%u)\n",
                e->name, (int)handle, blobsz);
        GPU_DECLINE();
    }

    gp->handle = handle;
    gp->prepared = 1;
    return gp;

#undef GPU_DECLINE
}

/* ---- graphics helpers ---------------------------------------------------- */

/* Bit-pattern of a float, for packing into the u32 uniform blob (a float
 * uniform is stored as its IEEE bits, an int as its two's-complement value). */
static uint32_t gfx_f2u(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

/* Clamp a [0,1] float to a UNORM byte, matching cpu_raster.c's f2u8 / cmdexec's
 * cc_u8 so the GPU-side clear colour equals the host clear the executor wrote. */
static uint8_t gfx_u8(float v)
{
    if (v <= 0.0f) return 0;
    if (v >= 1.0f) return 255;
    return (uint8_t)(v * 255.0f + 0.5f);
}

/* Write nvals dwords into the packed per-draw uniform blob at the reflected
 * offset of `name` within one stage's region (base = that region's start in the
 * concatenated [xform | raster] blob).  A uniform the linker dead-stripped (the
 * kernel never reads it) is simply absent from the reflection table, which is
 * not an error: the value is unused, so skipping it is correct. */
static void gfx_pack(const struct pglc_uniform_binding *bs, uint32_t n,
                     uint32_t base, uint32_t *blob, const char *name,
                     const uint32_t *vals, uint32_t nvals)
{
    uint32_t i, k, span;
    for (i = 0; i < n; i++) {
        if (strcmp(bs[i].name, name) != 0)
            continue;
        span = bs[i].num_components < nvals ? bs[i].num_components : nvals;
        for (k = 0; k < span; k++)
            blob[base + bs[i].dword_offset + k] = vals[k];
        return;
    }
}

/* Deep-copy one compiled stage's uniform reflection table (name -> blob offset). */
static int gfx_copy_bindings(struct pglc_uniform_binding **dst, uint32_t *n,
                             const struct pglc_stage *st)
{
    *dst = NULL;
    *n = 0;
    if (st->num_uniform_bindings && st->uniform_bindings) {
        size_t nb = (size_t)st->num_uniform_bindings * sizeof(struct pglc_uniform_binding);
        *dst = (struct pglc_uniform_binding *)malloc(nb);
        if (!*dst)
            return -1;
        memcpy(*dst, st->uniform_bindings, nb);
        *n = st->num_uniform_bindings;
    }
    return 0;
}

/* Resolve one combined-image-sampler descriptor write to its image view + sampler
 * (the graphics twin of gpu_find_ssbo).  Returns 0 on success, -1 when the
 * (set,binding) is not written as a sampled image (which declines the draw rather
 * than sampling an unbound unit). */
static int gpu_find_sampler(const vk_draw_ctx *dc, uint32_t set, uint32_t binding,
                            vk_image_view **view, vk_sampler **smp)
{
    uint32_t s, i;
    for (s = 0; s < dc->set_count; s++) {
        const vk_descriptor_set *ds = dc->sets[s];
        uint32_t set_index = dc->first_set + s;
        if (!ds || set_index != set)
            continue;
        for (i = 0; i < ds->num_bindings; i++) {
            const vk_descriptor_binding *b = &ds->bindings[i];
            if (b->binding != binding)
                continue;
            if (b->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || !b->view)
                return -1;
            *view = b->view;
            *smp = b->sampler;
            return 0;
        }
    }
    return -1;
}

/* Resolve one uniform-buffer descriptor write to its host store (the UBO twin of
 * gpu_find_ssbo, used to source a flattened UBO member).  Returns 0 on success,
 * -1 when the (set,binding) is not written as a UNIFORM_BUFFER. */
static int gpu_find_ubo(const vk_draw_ctx *dc, uint32_t set, uint32_t binding,
                        void **host, size_t *size)
{
    uint32_t s, i;
    for (s = 0; s < dc->set_count; s++) {
        const vk_descriptor_set *ds = dc->sets[s];
        uint32_t set_index = dc->first_set + s;
        if (!ds || set_index != set)
            continue;
        for (i = 0; i < ds->num_bindings; i++) {
            const vk_descriptor_binding *b = &ds->bindings[i];
            void *base;
            if (b->binding != binding)
                continue;
            if (b->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || !b->buffer)
                return -1;
            base = vk_buffer_ptr(b->buffer);
            if (!base)
                return -1;
            *host = (char *)base + b->offset;
            *size = (size_t)(b->range == VK_WHOLE_SIZE
                                 ? (b->buffer->size - b->offset) : b->range);
            return 0;
        }
    }
    return -1;
}

/* Non-zero when a stage's reflected uniform table contains `name` (the linker
 * kept it).  A flattened UBO/push member that was dead-stripped from BOTH stages
 * needs no host value, so the draw does not decline when its buffer is unbound. */
static int gfx_reflected(const struct pglc_uniform_binding *bs, uint32_t n,
                         const char *name)
{
    uint32_t i;
    for (i = 0; i < n; i++)
        if (strcmp(bs[i].name, name) == 0)
            return 1;
    return 0;
}

/* Decode one vertex attribute component set to floats.  The GPU attribute stream
 * is plain float[], so every format must be widened here.  This MUST stay in
 * lock-step with cpu_raster.c decode_attr: an attribute format the GPU path
 * decoded differently (or not at all) would silently mis-render on the GPU while
 * the CPU fallback looked correct -- e.g. ImGui's packed R8G8B8A8_UNORM vertex
 * colour fell through to the {0,0,0,1} default and drew a solid black box.  An
 * unsupported format leaves the {0,0,0,1} default exactly like the CPU. */
static void gfx_decode_attr(VkFormat f, const uint8_t *p, float *out)
{
    out[0] = out[1] = out[2] = 0.0f;
    out[3] = 1.0f;
    switch (f) {
    case VK_FORMAT_R32_SFLOAT:
        out[0] = *(const float *)p; break;
    case VK_FORMAT_R32G32_SFLOAT:
        out[0] = ((const float *)p)[0]; out[1] = ((const float *)p)[1]; break;
    case VK_FORMAT_R32G32B32_SFLOAT:
        out[0] = ((const float *)p)[0]; out[1] = ((const float *)p)[1];
        out[2] = ((const float *)p)[2]; break;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        out[0] = ((const float *)p)[0]; out[1] = ((const float *)p)[1];
        out[2] = ((const float *)p)[2]; out[3] = ((const float *)p)[3]; break;
    case VK_FORMAT_R8_UNORM:
        out[0] = p[0] / 255.0f; break;
    case VK_FORMAT_R8G8_UNORM:
        out[0] = p[0] / 255.0f; out[1] = p[1] / 255.0f; break;
    case VK_FORMAT_R8G8B8A8_UNORM:
        out[0] = p[0] / 255.0f; out[1] = p[1] / 255.0f;
        out[2] = p[2] / 255.0f; out[3] = p[3] / 255.0f; break;
    case VK_FORMAT_B8G8R8A8_UNORM:
        out[0] = p[2] / 255.0f; out[1] = p[1] / 255.0f;
        out[2] = p[0] / 255.0f; out[3] = p[3] / 255.0f; break;
    case VK_FORMAT_R32_UINT:
        out[0] = (float)*(const uint32_t *)p; break;
    case VK_FORMAT_R32G32_UINT:
        out[0] = (float)((const uint32_t *)p)[0];
        out[1] = (float)((const uint32_t *)p)[1]; break;
    case VK_FORMAT_R32G32B32_UINT:
        out[0] = (float)((const uint32_t *)p)[0];
        out[1] = (float)((const uint32_t *)p)[1];
        out[2] = (float)((const uint32_t *)p)[2]; break;
    case VK_FORMAT_R32G32B32A32_UINT:
        out[0] = (float)((const uint32_t *)p)[0];
        out[1] = (float)((const uint32_t *)p)[1];
        out[2] = (float)((const uint32_t *)p)[2];
        out[3] = (float)((const uint32_t *)p)[3]; break;
    case VK_FORMAT_R16_SFLOAT: {
        /* half -> float */
        uint16_t h = *(const uint16_t *)p;
        uint32_t sign = (uint32_t)(h & 0x8000) << 16;
        uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff;
        uint32_t f32;
        if (exp == 0) f32 = sign;                    /* flush denormals to 0 */
        else if (exp == 31) f32 = sign | 0x7f800000 | (man << 13);
        else f32 = sign | ((exp + 112) << 23) | (man << 13);
        memcpy(&out[0], &f32, 4);
        break;
    }
    default:
        break;   /* unsupported: leave the {0,0,0,1} default (matches the CPU) */
    }
}

/* ---- lazy per-pipeline graphics prepare ---------------------------------- */

/* Locate the pipeline's VS / FS entries exactly like cpu_draw does.  Either may
 * come back NULL (a pipeline with no fragment stage is legal). */
static void gfx_find_stages(const vk_pipeline *p, const spirv_module **vmod,
                            const spirv_entry **ve, const spirv_module **fmod,
                            const spirv_entry **fe)
{
    uint32_t i;
    *vmod = NULL; *ve = NULL; *fmod = NULL; *fe = NULL;
    for (i = 0; i < p->num_stages; i++) {
        if (!p->stages[i].module || !p->stages[i].module->module)
            continue;
        if (p->stages[i].stage == VK_SHADER_STAGE_VERTEX_BIT) {
            *vmod = p->stages[i].module->module;
            *ve = spirv_find_entry(*vmod,
                    p->stages[i].entry[0] ? p->stages[i].entry : NULL,
                    SPIRV_EXEC_VERTEX);
        } else if (p->stages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
            *fmod = p->stages[i].module->module;
            *fe = spirv_find_entry(*fmod,
                    p->stages[i].entry[0] ? p->stages[i].entry : NULL,
                    SPIRV_EXEC_FRAGMENT);
        }
    }
}

/* gfx1151 fast graphics paths reuse the precompiled OpenGL tile kernels
 * (geom_xform_color + geom_raster for opaque coloured meshes, and
 * geom_xform_texcol + geom_raster_texcol_tile for ImGui's textured overlay).
 * The descriptor table maps the Vulkan source hashes to those SASS kernels;
 * these predicates identify the layouts they accept and the wire overrides
 * applied before serialization. */
static int gfx_src_is_strix_color(const spirv_geom_layout *L)
{
    uint32_t comps[2] = {0, 0};
    int j;
    if (!L->fs_present || L->num_samplers != 0 || L->num_attrs != 2 ||
        L->num_varyings != 1 || L->attr_stride != 8u ||
        L->vout_stride != 12u || L->geom_tpw != 256u)
        return 0;
    for (j = 0; j < L->num_attrs; j++)
        if (L->attrs[j].location < 2)
            comps[L->attrs[j].location] = L->attrs[j].comps;
    return comps[0] == 4u && comps[1] == 4u && L->varyings[0].comps == 4u;
}

static int gfx_src_is_strix_imgui(const spirv_geom_layout *L)
{
    uint32_t comps[3] = {0, 0, 0};
    int j;
    if (!L->fs_present || L->num_samplers != 1 || L->num_attrs != 3 ||
        L->num_varyings != 2 || L->attr_stride != 8u ||
        L->vout_stride != 16u || L->geom_tpw != 0u)
        return 0;
    for (j = 0; j < L->num_attrs; j++)
        if (L->attrs[j].location < 3)
            comps[L->attrs[j].location] = L->attrs[j].comps;
    return comps[0] == 2u && comps[1] == 2u && comps[2] == 4u;
}

static int gfx_fast_color_layout(const spirv_geom_layout *L)
{
    return L->fs_present && L->num_samplers == 0 && L->num_attrs == 2 &&
           L->num_varyings == 1 && L->geom_tpw == 0u &&
           L->vout_stride == 8u && L->attr_stride == 3u;
}

static int gfx_fast_imgui_layout(const spirv_geom_layout *L)
{
    return L->fs_present && L->num_samplers == 1 && L->num_attrs == 3 &&
           L->num_varyings == 2 && L->geom_tpw == 32u &&
           L->vout_stride == 12u && L->attr_stride == 10u;
}

/* Generate + compile + serialize + upload the pipeline's two-pass geom kernels
 * once (the graphics twin of gpu_prepare).  Runs at most once per pipeline; a
 * decline simply leaves gp->gfx clear so gpu_draw replays on the CPU rasterizer
 * (or, if the fullscreen route succeeded, uses that instead). */
static void gpu_build_geom(vk_pipeline *p, gpu_pipeline *gp)
{
    const spirv_module *vmod = NULL, *fmod = NULL;
    const spirv_entry *ve = NULL, *fe = NULL;
    spirv_geom_kernels kern;
    struct pglc_program res_x, res_r;
    struct pglc_blob_opts opts;
    struct pglc_stage *sx, *sr;
    vk_gpu_cache_rec *rec;
    char err[256];
    uint32_t blobsz, gpu_ver, gflags = 0;
    uint64_t key;
    void *blob = NULL;
    int32_t handle;

    if (gp->gfx_tried)
        return;
    gp->gfx_tried = 1;

/* GFX_DECLINE() only bails out: EVERY call site releases the temporaries with
 * GFX_CLEANUP() first, so this macro must NOT free anything itself (doing so
 * double-freed kern/res/blob on every decline path). */
#define GFX_DECLINE() do { return; } while (0)
#define GFX_CLEANUP() do { \
        free(kern.xform); free(kern.raster); \
        pglc_program_free(&res_x); pglc_program_free(&res_r); \
        free(blob); \
    } while (0)

    memset(&kern, 0, sizeof(kern));
    memset(&res_x, 0, sizeof(res_x));
    memset(&res_r, 0, sizeof(res_r));

    gfx_find_stages(p, &vmod, &ve, &fmod, &fe);
    if (!vmod || !ve) {
        fprintf(stderr, "vulkan-gpu: gfx prepare decline: no usable vertex stage\n");
        GFX_CLEANUP();
        GFX_DECLINE();   /* no vertex shader: nothing to offload */
    }

    /* 1. generate the two GLSL ES 3.10 compute kernels from VS (+ optional FS).
     *    On Adreno 690 a BLENDED draw requests the PIXEL-OWNED raster shape:
     *    the daemon launches a pixel grid and each pixel resolves its own
     *    triangles in submission order, so overlapping blended triangles
     *    cannot race on the framebuffer (the cooperative per-triangle shape
     *    runs its workgroups unordered -- proven on-device to corrupt the
     *    ImGui overlay).  Other backends keep the default shapes.  On apple/m4
     *    (Apple9) the machine compiler has no texture-sampling port, so FS
     *    samplers are lowered to software-sampled SSBO reads instead. */
    gpu_ver = vkclient_gpu_version();
    {
        if (gpu_ver == 690u && p->blend_enable)
            gflags |= SPIRV_GEOM_PIXEL_OWNED;
        if (gpu_ver == 8132u) {
            /* Apple9 has no shared memory/barriers: both default raster shapes
             * race on frame/render order.  Request the race-free shape for the
             * pipeline's state: opaque depth-tested draws use the ordered
             * depth-prepass + colour-pass kernel (kind 6); blended or
             * depth-disabled draws (ImGui HUD) use the pixel-ordered kernel
             * (kind 7, one lane per pixel walking triangles in order). */
            gflags |= SPIRV_GEOM_SOFT_TEX;
            if (p->blend_enable || !p->depth_test_enable)
                gflags |= SPIRV_GEOM_PIXEL_ORDERED;
            else
                gflags |= SPIRV_GEOM_ORDERED_PASS;
        }
        if (spirv_to_geom_kernels_ex((spirv_module *)vmod, ve, (spirv_module *)fmod, fe,
                                     gflags, &kern, err, sizeof(err)) != 0) {
            fprintf(stderr, "vulkan-gpu: geom kernel generation DECLINED: %.200s\n",
                    err[0] ? err : "(no reason)");
            GFX_CLEANUP();   /* a failed generation may still leave a partial kern */
            GFX_DECLINE();
        }
    }

    int fast_color = 0, fast_imgui = 0;
    if (gpu_ver == 1151u || gpu_ver == 1210u) {
        if (gpu_ver == 1151u && gfx_src_is_strix_color(&kern.layout)) {
            /* geom_xform_color + geom_raster: opaque, depth LESS+write,
             * unculled, pre-coloured vertices (two float4 streams). */
            if (p->cull_mode != VK_CULL_MODE_NONE || !p->depth_test_enable ||
                p->depth_compare != VK_COMPARE_OP_LESS || !p->depth_write_enable ||
                p->blend_enable) {
                GFX_CLEANUP();
                GFX_DECLINE();
            }
            fast_color = 1;
            kern.layout.attr_stride = 3u;
            kern.layout.vout_stride = 8u;
            kern.layout.geom_tpw    = 0u;
        } else if (gfx_src_is_strix_imgui(&kern.layout)) {
            /* geom_xform_texcol + geom_raster_texcol_tile: ImGui's canonical
             * SRC_ALPHA/ONE_MINUS_SRC_ALPHA blend, no depth, unculled. */
            if (!p->blend_enable || p->depth_test_enable ||
                p->cull_mode != VK_CULL_MODE_NONE ||
                p->color_op != VK_BLEND_OP_ADD ||
                p->src_color != VK_BLEND_FACTOR_SRC_ALPHA ||
                p->dst_color != VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA ||
                p->alpha_op != VK_BLEND_OP_ADD ||
                p->src_alpha != VK_BLEND_FACTOR_ONE ||
                p->dst_alpha != VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA) {
                GFX_CLEANUP();
                GFX_DECLINE();
            }
            fast_imgui = 1;
            kern.layout.attr_stride = 10u;
            kern.layout.vout_stride = 12u;
            kern.layout.geom_tpw    = 32u;
        }
    }

    /* 1b. disk cache (see gpu_prepare for the staleness argument).  The key
     *     covers BOTH generated kernels, so a record is served only when the
     *     xform and the raster source are each byte-identical to what was
     *     compiled before.  This is the most expensive prepare in the whole
     *     back-end - it pays the mesa compile twice, and the raster kernel is a
     *     large generated source (the full rasterizer harness plus the user's
     *     fragment body inlined into it) - so it is also where the cache saves
     *     the most. */
    key = vk_gpu_cache_key(kern.xform, kern.raster);
    rec = vk_gpu_cache_load(gpu_ver, VK_GPU_CACHE_GFX, key);
    if (rec) {
        handle = vk_gfx_program_upload(rec->blob, rec->blob_size);
        if (handle >= 0) {
            gp->glayout      = rec->glayout;
            gp->geom_kind    = (gpu_ver == 8132u)
                ? ((gflags & SPIRV_GEOM_PIXEL_ORDERED) ? 7u : 6u) : 5u;
            gp->xf_dwords    = rec->a_dwords;
            gp->rs_dwords    = rec->b_dwords;
            gp->xf_bindings  = rec->a_bindings;   /* stolen from the record */
            rec->a_bindings  = NULL;
            gp->nxf_bindings = rec->a_nbindings;
            gp->rs_bindings  = rec->b_bindings;   /* stolen from the record */
            rec->b_bindings  = NULL;
            gp->nrs_bindings = rec->b_nbindings;
            vk_gpu_cache_rec_free(rec);
            GFX_CLEANUP();   /* res_x/res_r are still zeroed, blob still NULL */
            gp->gfx    = 1;
            gp->handle = handle;
            return;
        }
        fprintf(stderr, "vulkan-gpu: cached gfx blob UPLOAD failed (handle=%d): recompiling\n",
                (int)handle);
        vk_gpu_cache_rec_free(rec);
    }

    /* 2. compile both with the on-device mesa backend (pass 1 = xform, pass 2 =
     *    raster).  Each lands in its own pglc_program's COMPUTE stage. */
    if (!pglc_compile_compute_raw(kern.xform, &res_x) || !res_x.success ||
        res_x.stage[PGLC_STAGE_COMPUTE].code_words == 0) {
        fprintf(stderr, "vulkan-gpu: XFORM kernel pglc compile FAILED: %.400s\n",
                res_x.log[0] ? res_x.log : "(no log)");
        GFX_CLEANUP();
        GFX_DECLINE();
    }
    if (!pglc_compile_compute_raw(kern.raster, &res_r) || !res_r.success ||
        res_r.stage[PGLC_STAGE_COMPUTE].code_words == 0) {
        fprintf(stderr, "vulkan-gpu: RASTER kernel pglc compile FAILED: %.400s\n",
                res_r.log[0] ? res_r.log : "(no log)");
        GFX_CLEANUP();
        GFX_DECLINE();
    }

    sx = &res_x.stage[PGLC_STAGE_COMPUTE];
    sr = &res_r.stage[PGLC_STAGE_COMPUTE];
    gp->glayout   = kern.layout;
    gp->xf_dwords = sx->uniform_blob_dwords;   /* the daemon's blob split point */
    gp->rs_dwords = sr->uniform_blob_dwords;
    if (gfx_copy_bindings(&gp->xf_bindings, &gp->nxf_bindings, sx) != 0 ||
        gfx_copy_bindings(&gp->rs_bindings, &gp->nrs_bindings, sr) != 0) {
        GFX_CLEANUP();
        GFX_DECLINE();
    }

    /* 3. serialize (main = raster/cs, xform = cs2) with geom_kind 5, the raster
     *    grid shape the transpiler chose, and the VERSION-6 stream strides.  The
     *    raster kernel is emitted in one of two shapes (see spirv_to_glsl.h):
     *    a NON-TEXTURED (gouraud) FS is ONE-LANE-PER-TRIANGLE, so geom_tpw = 256
     *    (the 16x16 lane count) and the daemon dispatches ceil(ntris/256) wide
     *    workgroups; a TEXTURED FS (imgui) is COOPERATIVE one-workgroup-per-
     *    triangle, so geom_tpw = 0 and the daemon dispatches ntris 8x8 workgroups
     *    whose 64 lanes tile each triangle's bbox.  The wide grid is the whole
     *    perf point for a mesh (the CSD charges ~3us of fixed overhead PER
     *    workgroup); the cooperative shape is the perf point for the few huge
     *    triangles of a GUI overlay.  On Adreno 690 a BLENDED draw instead uses
     *    the PIXEL-OWNED shape (see spirv_to_glsl.h): geom_tpw = 256 with a 16x16
     *    raster, but the marker in the source makes the compiler serialize a
     *    pixel-owned blob, so the daemon launches a pixel grid over the dispatch
     *    window and each lane owns one framebuffer pixel -- ordered blending
     *    without the per-triangle workgroup race.  A nonzero geom_tpw MUST equal
     *    the raster local_size product or the daemon declines the program -- the
     *    transpiler guarantees both.  A VS with no inputs reports attr_stride 0;
     *    the blob field must be >= 1 (the daemon validates [1,64]), and the generated
     *    kernel reads no vattr in that case, so a 1-float dummy stride is staged. */
    memset(&opts, 0, sizeof(opts));
    if (fast_color) {
        opts.geom_kind   = 1;   /* pos float3 + col float4 -> vout stride 8 */
        opts.geom_tpw    = 0;
        opts.vout_stride = 8;
        opts.attr_stride = 3;
    } else if (fast_imgui) {
        opts.geom_kind   = 4;   /* interleaved pos/uv/color stride 10, raster tiles */
        opts.geom_tpw    = 32;
        opts.vout_stride = 12;
        opts.attr_stride = 10;
    } else if (gpu_ver == 8132u) {
        /* Apple9 ordered shapes (see spirv_to_glsl.h): kind 6 draws the
         * depth prepass + colour pass from one kernel; kind 7 launches the
         * pixel grid (geom_tpw 0). */
        opts.geom_kind   = (gflags & SPIRV_GEOM_PIXEL_ORDERED) ? 7u : 6u;
        opts.geom_tpw    = kern.layout.geom_tpw;
        opts.vout_stride = kern.layout.vout_stride;
        opts.attr_stride = kern.layout.attr_stride ? kern.layout.attr_stride : 1u;
    } else {
        opts.geom_kind   = 5;
        opts.geom_tpw    = kern.layout.geom_tpw;
        opts.vout_stride = kern.layout.vout_stride;
        opts.attr_stride = kern.layout.attr_stride ? kern.layout.attr_stride : 1u;
    }
    blobsz = pglc_program_serialize(&res_r, &res_x, &opts, NULL, 0);
    if (blobsz == 0) {
        GFX_CLEANUP();
        GFX_DECLINE();
    }
    blob = malloc(blobsz);
    if (!blob) {
        GFX_CLEANUP();
        GFX_DECLINE();
    }
    if (pglc_program_serialize(&res_r, &res_x, &opts, blob, blobsz) == 0) {
        GFX_CLEANUP();
        GFX_DECLINE();
    }

    handle = vk_gfx_program_upload(blob, blobsz);
    /* Persist only a blob the daemon accepted (see gpu_prepare). */
    if (handle >= 0)
        vk_gpu_cache_store_gfx(gpu_ver, key, &gp->glayout,
                               gp->xf_dwords, gp->xf_bindings, gp->nxf_bindings,
                               gp->rs_dwords, gp->rs_bindings, gp->nrs_bindings,
                               blob, blobsz);
    GFX_CLEANUP();

    if (handle < 0)
        GFX_DECLINE();

    gp->gfx    = 1;
    gp->geom_kind = opts.geom_kind;
    gp->handle = handle;
    return;

#undef GFX_CLEANUP
#undef GFX_DECLINE
}

/* Generate + compile + serialize + upload the pipeline's FULLSCREEN kernel (the
 * pixel-parallel compute route, geom_kind 0).  Runs at most once per pipeline.
 * A decline leaves gp->fs_ok clear and gpu_draw falls back to the two-pass
 * rasterizer (or the CPU), so this can only ever add speed. */
static void gpu_build_fs(vk_pipeline *p, gpu_pipeline *gp)
{
    const spirv_module *vmod = NULL, *fmod = NULL;
    const spirv_entry *ve = NULL, *fe = NULL;
    struct pglc_program res;
    struct pglc_blob_opts opts;
    struct pglc_stage *cs;
    vk_gpu_cache_rec *rec;
    char *glsl = NULL, err[256];
    uint32_t blobsz, gpu_ver;
    uint64_t key;
    void *blob = NULL;
    int32_t handle;

    if (gp->fs_tried)
        return;
    gp->fs_tried = 1;

    gfx_find_stages(p, &vmod, &ve, &fmod, &fe);
    if (!fmod || !fe) {
        fprintf(stderr, "vulkan-gpu: fs prepare decline: no usable fragment stage\n");
        return;
    }

    /* 1. generate the one-invocation-per-pixel kernel (re-runs the structural
     *    gate, so a caller may simply try this and fall back on decline). */
    if (spirv_to_fullscreen_kernel((spirv_module *)fmod, fe, &gp->fslayout,
                                   &glsl, err, sizeof(err)) != 0 || !glsl) {
        fprintf(stderr, "vulkan-gpu: fullscreen kernel DECLINED: %.200s\n",
                err[0] ? err : "(no reason)");
        return;
    }

    /* 1b. disk cache.  Single-source key (the geom pair's key covers two texts,
     *     so the two records can never collide) and the record's glayout carries
     *     fs_route, which the loader's struct-size check also guards. */
    gpu_ver = vkclient_gpu_version();
    key = vk_gpu_cache_key(glsl, NULL);
    rec = vk_gpu_cache_load(gpu_ver, VK_GPU_CACHE_GFX, key);
    if (rec) {
        handle = vk_gfx_program_upload(rec->blob, rec->blob_size);
        if (handle >= 0) {
            gp->fslayout     = rec->glayout;
            gp->fs_dwords    = rec->b_dwords;
            gp->fs_bindings  = rec->b_bindings;   /* stolen from the record */
            rec->b_bindings  = NULL;
            gp->nfs_bindings = rec->b_nbindings;
            vk_gpu_cache_rec_free(rec);
            free(glsl);
            gp->fs_handle = handle;
            gp->fs_ok     = 1;
            return;
        }
        fprintf(stderr, "vulkan-gpu: cached fullscreen blob UPLOAD failed (handle=%d): recompiling\n",
                (int)handle);
        vk_gpu_cache_rec_free(rec);
    }

    /* 2. compile with the on-device mesa backend. */
    memset(&res, 0, sizeof(res));
    if (!pglc_compile_compute_raw(glsl, &res) || !res.success ||
        res.stage[PGLC_STAGE_COMPUTE].code_words == 0) {
        fprintf(stderr, "vulkan-gpu: FULLSCREEN kernel pglc compile FAILED: %.400s\n",
                res.log[0] ? res.log : "(no log)");
        fprintf(stderr, "---- generated GLSL ----\n%s---- end GLSL ----\n", glsl);
        free(glsl);
        pglc_program_free(&res);
        return;
    }
    free(glsl);

    cs = &res.stage[PGLC_STAGE_COMPUTE];
    gp->fs_dwords = cs->uniform_blob_dwords;
    if (gfx_copy_bindings(&gp->fs_bindings, &gp->nfs_bindings, cs) != 0) {
        pglc_program_free(&res);
        return;
    }

    /* 3. serialize as a PLAIN compute program: geom_kind 0, no xform stage and
     *    both stream strides zero.  adreno_3d.c's program_load_locked requires
     *    exactly that triple for is_geom == 0, and its draw_locked then ignores
     *    the geometry request entirely and derives the grid from the framebuffer
     *    size and this kernel's local_size. */
    memset(&opts, 0, sizeof(opts));
    opts.geom_kind   = 0;
    opts.geom_tpw    = 0;
    opts.vout_stride = 0;
    opts.attr_stride = 0;
    blobsz = pglc_program_serialize(&res, NULL, &opts, NULL, 0);
    if (blobsz == 0) {
        pglc_program_free(&res);
        return;
    }
    blob = malloc(blobsz);
    if (!blob) {
        pglc_program_free(&res);
        return;
    }
    if (pglc_program_serialize(&res, NULL, &opts, blob, blobsz) == 0) {
        free(blob);
        pglc_program_free(&res);
        return;
    }

    handle = vk_gfx_program_upload(blob, blobsz);
    /* Persist only a blob the daemon accepted (see gpu_prepare). */
    if (handle >= 0)
        vk_gpu_cache_store_gfx(gpu_ver, key, &gp->fslayout,
                               0u, NULL, 0u,
                               gp->fs_dwords, gp->fs_bindings, gp->nfs_bindings,
                               blob, blobsz);
    free(blob);
    pglc_program_free(&res);

    if (handle < 0) {
        fprintf(stderr, "vulkan-gpu: fullscreen UPLOAD failed (handle=%d blobsz=%u)\n",
                (int)handle, blobsz);
        return;
    }
    gp->fs_handle = handle;
    gp->fs_ok     = 1;
}

/* ---- fullscreen eligibility ---------------------------------------------- */

/* Latch (once per pipeline) whether the fragment entry passes
 * spirv_fullscreen_gate(): its output is a pure function of gl_FragCoord.xy plus
 * uniforms and sampled textures, with no varyings, no gl_FrontFacing and no
 * discard.  Necessary but NOT sufficient - the draw must also cover the whole
 * render target (gfx_fs_coverage) and use no depth / blend / culling. */
static int gfx_fs_gate(vk_pipeline *p, gpu_pipeline *gp)
{
    const spirv_module *vmod = NULL, *fmod = NULL;
    const spirv_entry *ve = NULL, *fe = NULL;
    char err[192];

    if (gp->gate_checked)
        return gp->gate_usable;
    gp->gate_checked = 1;
    gp->gate_usable  = 0;
    gfx_find_stages(p, &vmod, &ve, &fmod, &fe);
    if (!fmod || !fe)
        return 0;
    if (spirv_fullscreen_gate((spirv_module *)fmod, fe, err, sizeof(err)) != 0) {
        fprintf(stderr, "vulkan-gpu: fullscreen gate DECLINED: %.200s\n",
                err[0] ? err : "(no reason)");
        return 0;
    }
    gp->gate_usable = 1;
    return 1;
}

/* ---- fullscreen coverage verification ------------------------------------
 * Prove that this draw's triangles rasterise EVERY pixel of the render target,
 * so replacing the per-triangle rasterizer with one invocation per pixel cannot
 * change the image.  The predicate is cpu_raster.c's own: raster_triangle's
 * float edge() at pixel centres (px+0.5, py+0.5), boundary-inclusive, area == 0
 * skipped, bbox clamped to floor(min)/ceil(max).  The caller has already proven
 * the clip rect covers the whole target and that depth / blend / culling are
 * off, so cpu_raster's covered set is exactly {pixels passing edge()} and it is
 * a subset of [0,rt_w) x [0,rt_h).
 *
 * Overlapping coverage is harmless: the FS output depends only on
 * gl_FragCoord.xy, so any triangle covering a pixel writes the same value.
 *
 * Returns 1 = full coverage, 0 = not provable (caller must use the geom route).
 */
static float gfx_fs_edge(float ax, float ay, float bx, float by, float cx, float cy)
{
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

static int gfx_fs_coverage(vk_pipeline *p, vk_draw_ctx *dc, const VkViewport *vp,
                           uint32_t nverts, uint32_t firstVertex,
                           uint32_t firstInstance,
                           const uint32_t *index_data,
                           uint32_t rt_w, uint32_t rt_h)
{
    uint8_t *cov = NULL;
    float   *scr = NULL;
    size_t   nbits, nbytes;
    uint32_t i, k;
    int      ok = 0;

    nbits  = (size_t)rt_w * rt_h;
    nbytes = (nbits + 7u) / 8u;
    if (nbits == 0 || nbytes > (4u << 20))
        return 0;   /* absurd target: do not attempt the proof */

    cov = (uint8_t *)calloc(1, nbytes);
    scr = (float *)malloc((size_t)nverts * 2u * sizeof(float));
    if (!cov || !scr)
        goto out;

    /* 1. screen positions, from the REAL vertex shader (the fullscreen kernel
     *    never runs it, so this is the only thing tying the route to this draw's
     *    actual geometry).  A vertex the interpreter declines kills the proof. */
    for (i = 0; i < nverts; i++) {
        uint32_t vi = index_data ? index_data[i] : (firstVertex + i);
        if (cpu_vertex_screen(p, dc, vp, vi, firstInstance,
                              &scr[i * 2u], &scr[i * 2u + 1u]) != 0)
            goto out;
    }

    /* 2. mark every pixel cpu_raster would fill. */
    for (i = 0; i + 2u < nverts; i += 3u) {
        const float *s0 = &scr[i * 2u], *s1 = &scr[i * 2u + 2u], *s2 = &scr[i * 2u + 4u];
        float area = gfx_fs_edge(s0[0], s0[1], s1[0], s1[1], s2[0], s2[1]);
        float minx, miny, maxx, maxy;
        int x0i, y0i, x1i, y1i, px, py;
        if (area == 0.0f)
            continue;   /* cpu_raster skips degenerate triangles */
        minx = s0[0]; if (s1[0] < minx) minx = s1[0]; if (s2[0] < minx) minx = s2[0];
        maxx = s0[0]; if (s1[0] > maxx) maxx = s1[0]; if (s2[0] > maxx) maxx = s2[0];
        miny = s0[1]; if (s1[1] < miny) miny = s1[1]; if (s2[1] < miny) miny = s2[1];
        maxy = s0[1]; if (s1[1] > maxy) maxy = s1[1]; if (s2[1] > maxy) maxy = s2[1];
        x0i = (int)floorf(minx); y0i = (int)floorf(miny);
        x1i = (int)ceilf(maxx);  y1i = (int)ceilf(maxy);
        if (x0i < 0) x0i = 0;
        if (y0i < 0) y0i = 0;
        if (x1i > (int)rt_w) x1i = (int)rt_w;
        if (y1i > (int)rt_h) y1i = (int)rt_h;
        for (py = y0i; py < y1i; py++) {
            for (px = x0i; px < x1i; px++) {
                float cx = (float)px + 0.5f, cy = (float)py + 0.5f;
                float w0 = gfx_fs_edge(s1[0], s1[1], s2[0], s2[1], cx, cy);
                float w1 = gfx_fs_edge(s2[0], s2[1], s0[0], s0[1], cx, cy);
                float w2 = gfx_fs_edge(s0[0], s0[1], s1[0], s1[1], cx, cy);
                size_t bit = (size_t)py * rt_w + (size_t)px;
                if (area > 0.0f) { if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) continue; }
                else             { if (w0 > 0.0f || w1 > 0.0f || w2 > 0.0f) continue; }
                cov[bit >> 3] |= (uint8_t)(1u << (bit & 7u));
            }
        }
    }

    /* 3. every pixel must be marked. */
    ok = 1;
    for (k = 0; k < nbits; k++)
        if (!(cov[k >> 3] & (1u << (k & 7u)))) { ok = 0; break; }

out:
    free(cov);
    free(scr);
    return ok;
}

/* FNV-1a over a byte range, chained into h. */
static uint64_t gfx_fs_hash(uint64_t h, const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    size_t i = 0;
    while (i + 8u <= n) {
        uint64_t w;
        memcpy(&w, b + i, 8u);
        h ^= w;
        h *= 1099511628211ull;
        i += 8u;
    }
    while (i < n) {
        h ^= b[i];
        h *= 1099511628211ull;
        i++;
    }
    return h;
}

/* Hash everything the vertex positions of this draw depend on, so a cached
 * coverage verdict can never outlive the geometry it was computed for.  That is
 * the vertex-attribute bytes actually addressed, the index array, the push
 * constants and every UBO the vertex stage references (a UBO-driven MVP would
 * otherwise defeat a vertex-byte-only hash), plus the viewport / scissor / target
 * geometry.  Returns 0 when the input is too large to hash per draw, which
 * disables the fullscreen route for this draw rather than risking a stale
 * verdict. */
static uint64_t gfx_fs_cov_key(vk_pipeline *p, vk_draw_ctx *dc,
                               const VkViewport *vp, uint32_t nverts,
                               uint32_t firstVertex, uint32_t firstInstance,
                               const uint32_t *index_data,
                               uint32_t rt_w, uint32_t rt_h)
{
    const spirv_module *vmod = NULL, *fmod = NULL;
    const spirv_entry *ve = NULL, *fe = NULL;
    spirv_binding_desc bd[SPIRV_MAX_BINDINGS];
    uint64_t h = 1469598103934665603ull;
    size_t   budget = 8u << 20;
    uint32_t i, maxidx = 0, nb;
    int      nbnd;

    gfx_find_stages(p, &vmod, &ve, &fmod, &fe);
    if (!vmod || !ve)
        return 0;

    h = gfx_fs_hash(h, &nverts, sizeof(nverts));
    h = gfx_fs_hash(h, &firstVertex, sizeof(firstVertex));
    h = gfx_fs_hash(h, &firstInstance, sizeof(firstInstance));
    h = gfx_fs_hash(h, &rt_w, sizeof(rt_w));
    h = gfx_fs_hash(h, &rt_h, sizeof(rt_h));
    h = gfx_fs_hash(h, vp, sizeof(*vp));
    h = gfx_fs_hash(h, &dc->has_sc, sizeof(dc->has_sc));
    if (dc->has_sc)
        h = gfx_fs_hash(h, &dc->sc, sizeof(dc->sc));

    if (index_data) {
        size_t n = (size_t)nverts * sizeof(uint32_t);
        if (n > budget) return 0;
        budget -= n;
        h = gfx_fs_hash(h, index_data, n);
        for (i = 0; i < nverts; i++)
            if (index_data[i] > maxidx) maxidx = index_data[i];
    } else {
        maxidx = firstVertex + nverts - 1u;
    }

    for (i = 0; i < p->num_vtx_attrs; i++) {
        const vk_vertex_attr *a = &p->vtx_attrs[i];
        const uint8_t *base;
        vk_buffer *vb;
        uint32_t bb, stride = 0, ver = 0;
        int mapped = 0;
        size_t span;
        if (a->binding >= VK_MAX_VERTEX_BINDINGS || !dc->vb[a->binding])
            continue;
        vb = dc->vb[a->binding];
        for (bb = 0; bb < p->num_vtx_bindings; bb++)
            if (p->vtx_bindings[bb].binding == a->binding) {
                stride = p->vtx_bindings[bb].stride;
                break;
            }
        base = (const uint8_t *)vk_buffer_ptr(vb);
        if (!base)
            continue;
        base += dc->vb_off[a->binding] + a->offset;
        h = gfx_fs_hash(h, &stride, sizeof(stride));
        h = gfx_fs_hash(h, &a->offset, sizeof(a->offset));
        h = gfx_fs_hash(h, &a->format, sizeof(a->format));
        h = gfx_fs_hash(h, &dc->vb_off[a->binding], sizeof(dc->vb_off[a->binding]));
        /* hash the whole addressed span, gaps included: it is bounded by the
         * vertex count and keeps the key independent of the format's width.
         * A binding memory that is not currently mapped can only change through
         * map/flush/unmap, and those bump content_version, so identity+version
         * is a complete content key without touching the (often uncached)
         * vertex bytes every frame.  While mapped, the bytes may change under
         * the mapping, so hash them (in 64-bit chunks, not byte-by-byte). */
        span = (size_t)(maxidx + 1u) * stride;
        if (span > budget) return 0;
        budget -= span;
        if (vb->mem) {
            ver = vb->mem->content_version;
            mapped = (vb->mem->mapped != NULL);
            h = gfx_fs_hash(h, &vb->mem->host, sizeof(vb->mem->host));
            h = gfx_fs_hash(h, &vb->mem->size, sizeof(vb->mem->size));
            h = gfx_fs_hash(h, &ver, sizeof(ver));
        }
        h = gfx_fs_hash(h, &vb->offset, sizeof(vb->offset));
        if (mapped)
            h = gfx_fs_hash(h, base, span);
    }

    if (dc->push && dc->push_size) {
        if (dc->push_size > budget) return 0;
        budget -= dc->push_size;
        h = gfx_fs_hash(h, dc->push, dc->push_size);
    }

    nbnd = spirv_entry_bindings(vmod, ve, bd, (int)(sizeof(bd) / sizeof(bd[0])));
    for (i = 0; i < (uint32_t)nbnd; i++) {
        void *uh = NULL;
        size_t usz = 0;
        if (bd[i].kind != SPIRV_RES_UNIFORM_BUFFER)
            continue;
        if (gpu_find_ubo(dc, bd[i].set, bd[i].binding, &uh, &usz) != 0 || !uh)
            return 0;   /* referenced but unresolvable: never cache a verdict */
        if (usz > budget) return 0;
        budget -= usz;
        h = gfx_fs_hash(h, &bd[i].set, sizeof(bd[i].set));
        h = gfx_fs_hash(h, &bd[i].binding, sizeof(bd[i].binding));
        h = gfx_fs_hash(h, uh, usz);
    }
    nb = (uint32_t)nbnd;
    h = gfx_fs_hash(h, &nb, sizeof(nb));
    return h ? h : 1u;   /* 0 is reserved for "unhashable" */
}

/* Resolve the FS combined-image samplers of layout L into TMU texture slots.
 * Shared by the geom and fullscreen routes.  Returns 0 on success, -1 when a
 * unit the kernel samples cannot be bound (the caller declines rather than let
 * the daemon read an unbound TMU). */
static int gfx_resolve_tex(const vk_draw_ctx *dc, const spirv_geom_layout *L,
                           vk_gfx_tex *tex, uint32_t *ntex)
{
    uint32_t j;

    memset(tex, 0, sizeof(vk_gfx_tex) * VKCLIENT_MAX_TEX);
    *ntex = 0;
    /* The daemon binds tex[i] to the kernel's a6xx texture_index i, and ir3
     * numbers texture_index DENSELY in sampler declaration order (num_samp ==
     * the count, so the first sampler is always index 0 regardless of its
     * Vulkan descriptor binding).  The tex[] staging slot must therefore be the
     * dense sampler index j, NOT the raw Vulkan binding: a font sampler declared
     * at binding 1 still samples texture_index 0, and staging it at tex[1] would
     * leave tex[0] empty -- vkclient binds a contiguous run from unit 0, so it
     * would bind nothing and the daemon declines the draw (num_tex=0).  The
     * Vulkan (set,binding) is used only to LOOK UP the descriptor below. */
    for (j = 0; j < (uint32_t)L->num_samplers; j++) {
        uint32_t bset = L->sampler_set[j];
        uint32_t bbind = L->sampler_binding[j];
        vk_image_view *iv = NULL;
        vk_sampler *smp = NULL;
        vk_image *tim;
        void *th;
        uint32_t tbpp, tpitch;
        if (j >= VKCLIENT_MAX_TEX)
            return -1;
        /* the FS samples this unit, so it MUST be bound: decline rather than let
         * the kernel read an unbound TMU (the daemon declines that too). */
        if (gpu_find_sampler(dc, bset, bbind, &iv, &smp) != 0 || !iv || !iv->image)
            return -1;
        tim = iv->image;
        if (tim->format != VK_FORMAT_R8G8B8A8_UNORM &&
            tim->format != VK_FORMAT_R8G8B8A8_SRGB)
            return -1;   /* only tightly packed RGBA8 tiles into the TMU layout */
        th = vk_image_ptr(tim);
        tbpp = tim->bpp ? tim->bpp : vk_format_bpp(tim->format);
        tpitch = tim->row_pitch ? tim->row_pitch : tbpp * tim->extent.width;
        if (!th || tbpp != 4u || tpitch != tim->extent.width * 4u ||
            tim->extent.width == 0 || tim->extent.height == 0)
            return -1;
        tex[j].host   = th;
        tex[j].w      = tim->extent.width;
        tex[j].h      = tim->extent.height;
        tex[j].linear = (smp && (smp->mag == VK_FILTER_LINEAR ||
                                 smp->min_f == VK_FILTER_LINEAR)) ? 1 : 0;
        /* Content generation of the image backing: vkclient keys its tiled-texture
         * cache on it, so an unchanged sampled image is not reconverted per draw.
         * th is non-NULL here, which implies tim->mem is non-NULL. */
        tex[j].version = tim->mem ? tim->mem->content_version : 0u;
        if (j + 1u > *ntex)
            *ntex = j + 1u;
    }
    return 0;
}

/* Fill the per-draw uniform blob from a flattened UBO / push-constant member
 * list.  `bs`/`n`/`base` select which stage region the member is written into;
 * a name the linker dead-stripped from that stage is simply absent.  Returns 0
 * on success, -1 when a REFLECTED member's source cannot be resolved (the
 * caller declines rather than feed the kernel garbage). */
static int gfx_pack_flat(const vk_draw_ctx *dc, const spirv_geom_layout *L,
                         const struct pglc_uniform_binding *bs, uint32_t n,
                         uint32_t base, uint32_t *unif)
{
    uint32_t j;
    for (j = 0; j < (uint32_t)L->num_flat; j++) {
        const spirv_glsl_flat *fl = &L->flat[j];
        const uint8_t *src = NULL;
        uint32_t vals[16];
        if (fl->comps > 16u)
            return -1;
        if (!gfx_reflected(bs, n, fl->name))
            continue;   /* dead-stripped from this stage: no value required */
        if (fl->is_push) {
            if (dc->push && fl->offset + fl->comps * 4u <= dc->push_size)
                src = dc->push + fl->offset;
        } else {
            void *uh = NULL;
            size_t usz = 0;
            if (gpu_find_ubo(dc, fl->set, fl->binding, &uh, &usz) == 0 &&
                fl->offset + fl->comps * 4u <= usz)
                src = (const uint8_t *)uh + fl->offset;
        }
        if (!src)
            return -1;   /* reflected but unresolvable: the CPU replay is correct */
        memcpy(vals, src, (size_t)fl->comps * 4u);
        gfx_pack(bs, n, base, unif, fl->name, vals, fl->comps);
    }
    return 0;
}

/* ---- backend: compute dispatch ------------------------------------------- */

static VkResult gpu_dispatch(vk_command_buffer *cb, vk_draw_ctx *dc,
                             uint32_t gx, uint32_t gy, uint32_t gz)
{
    vk_pipeline *p = dc->pipeline;
    gpu_pipeline *gp;
    void    *arg_host[VKCLIENT_MAX_ARGS];
    uint32_t arg_size[VKCLIENT_MAX_ARGS];
    int      arg_shm[VKCLIENT_MAX_ARGS];
    uint32_t *unif = NULL;
    uint32_t  num_unif = 0;
    uint32_t  nargs = 0;
    uint32_t  wg[3];
    int32_t   rc;
    int       i;

    if (!p)
        return VK_ERROR_INITIALIZATION_FAILED;

    gp = gpu_prepare(p);
    if (!gp || gp->cpu_fallback || gp->handle < 0)
        return cpu_dispatch(cb, dc, gx, gy, gz);

    /* gather the bound storage buffers as SSBO host stores, indexed by the
     * flattened GLSL binding slot the transpiler emitted (args[] is positional). */
    memset(arg_host, 0, sizeof(arg_host));
    memset(arg_size, 0, sizeof(arg_size));
    memset(arg_shm, 0, sizeof(arg_shm));
    for (i = 0; i < gp->info.num_bindings; i++) {
        const spirv_glsl_binding *b = &gp->info.bindings[i];
        void *host = NULL;
        size_t sz = 0;
        if (b->kind != SPIRV_RES_STORAGE_BUFFER)
            continue;
        if (b->binding >= VKCLIENT_MAX_ARGS) {
            fprintf(stderr, "vulkan-gpu: dispatch fallback: binding %u >= VKCLIENT_MAX_ARGS\n", b->binding);
            return cpu_dispatch(cb, dc, gx, gy, gz);
        }
        if (gpu_find_ssbo(dc, b->set, b->binding_src, &host, &sz,
                          &arg_shm[b->binding]) != 0) {
            fprintf(stderr, "vulkan-gpu: dispatch fallback: SSBO (set=%u binding=%u) unresolvable\n", b->set, b->binding_src);
            return cpu_dispatch(cb, dc, gx, gy, gz);   /* unresolvable: CPU replay */
        }
        arg_host[b->binding] = host;
        arg_size[b->binding] = (uint32_t)sz;
        if (b->binding + 1u > nargs)
            nargs = b->binding + 1u;
    }

    /* the transpiled subset carries no scalar uniforms (UBO/push are declined),
     * so the reflected blob is normally empty; if the backend still reserved a
     * span, send it zero-filled to satisfy the daemon's size check. */
    if (gp->unif_dwords > 0u) {
        unif = (uint32_t *)calloc(gp->unif_dwords, sizeof(uint32_t));
        if (!unif)
            return cpu_dispatch(cb, dc, gx, gy, gz);
        num_unif = gp->unif_dwords;
    }

    wg[0] = gx; wg[1] = gy; wg[2] = gz;
    /* wg_size is the workgroup lane product (== local_size[0] for the 1-D
     * shapes every non-AGX backend accepts). */
    rc = vk_kernel_dispatch(gp->handle, wg,
                            gp->info.local_size[0] * gp->info.local_size[1] *
                            gp->info.local_size[2],
                            arg_host, arg_size, arg_shm, nargs, unif, num_unif);
    free(unif);

    if (rc == VKCLIENT_OK)
        return VK_SUCCESS;
    /* No device-wide failure latch: a later dispatch must be able to retry the
     * GPU.  Terminal staging is retained by vkclient until process exit. */
    fprintf(stderr, "vulkan-gpu: dispatch fallback: vk_kernel_dispatch rc=%d (handle=%d nargs=%u wg=%u,%u,%u ls=%u)\n",
            (int)rc, (int)gp->handle, nargs, wg[0], wg[1], wg[2], gp->info.local_size[0]);
    return cpu_dispatch(cb, dc, gx, gy, gz);
}

/* ---- backend: graphics draw (two-pass geom rasterizer, geom_kind 5) ------- */

/* Offload a graphics draw to the V3D two-pass geometry rasterizer when the
 * pipeline + draw state fall inside the supported subset; otherwise decline to
 * the (always-correct) CPU rasterizer.  The subset mirrors the feature face the
 * generated kernels reproduce pixel-exactly (see spirv_to_glsl.h): TRIANGLE_LIST,
 * a single RGBA8/BGRA8 colour attachment, <= 1 instance, no blend, depth off or
 * LESS+write, any viewport/scissor, <= 4 set-0 combined-image samplers.
 *
 * Everything the kernels cannot reproduce faithfully is DECLINED, never
 * mis-rendered: an unsupported construct (the transpiler declines it), an
 * unresolvable binding, an indexed draw whose VS reads gl_VertexID, a non-float
 * vertex format the stream cannot carry, or a negative daemon result all fall
 * back to cpu_draw, so enabling the GPU can only add speed, never change pixels.
 *
 * Depth model (v1): the raster kernel arbitrates depth on vkclient's PRIVATE
 * z canvas (24-bit unorm atomicMin, nearest-wins), NOT the host depth
 * attachment, and that canvas is neither seeded from nor written back to the
 * attachment.  A depth-enabled draw therefore requires the render pass to have
 * cleared colour and depth-to-1.0 (so the frame's first GPU draw's first_frame
 * fill reproduces both), and assumes the whole pass runs on the GPU; reading the
 * depth attachment after the pass, or interleaving a CPU draw in a depth pass,
 * are documented v1 boundaries that decline or stay consistent per-pass. */
/* Pack the vertex shader's mat4 UBO member into OpenGL xform's uMVP slot. */
static int gfx_pack_mvp_ubo(const vk_draw_ctx *dc, const spirv_geom_layout *L,
                            const struct pglc_uniform_binding *bs, uint32_t n,
                            uint32_t base, uint32_t *unif)
{
    uint32_t j;
    for (j = 0; j < (uint32_t)L->num_flat; j++) {
        const spirv_glsl_flat *fl = &L->flat[j];
        void *uh = NULL;
        size_t usz = 0;
        uint32_t vals[16];
        if (fl->is_push || fl->comps != 16u)
            continue;
        if (gpu_find_ubo(dc, fl->set, fl->binding, &uh, &usz) == 0 &&
            fl->offset + 64u <= usz) {
            memcpy(vals, (const uint8_t *)uh + fl->offset, 64u);
            gfx_pack(bs, n, base, unif, "uMVP", vals, 16);
            return 0;
        }
    }
    return -1;
}

/* Build OpenGL xform_texcol's uMVP from ImGui's two push-constant vec2s
 * (NDC scale + translate), flipping Y for the GL-y-up viewport convention. */
static int gfx_pack_imgui_mvp(const vk_draw_ctx *dc, const spirv_geom_layout *L,
                              const struct pglc_uniform_binding *bs, uint32_t n,
                              uint32_t base, uint32_t *unif)
{
    uint32_t j;
    float sx = 0.0f, sy = 0.0f, tx = 0.0f, ty = 0.0f, m[16];
    uint32_t vals[16];
    int have_s = 0, have_t = 0;
    if (!dc->push || dc->push_size < 16u)
        return -1;
    for (j = 0; j < (uint32_t)L->num_flat; j++) {
        const spirv_glsl_flat *fl = &L->flat[j];
        const float *f;
        if (!fl->is_push || fl->comps < 2u ||
            fl->offset + 8u > dc->push_size)
            continue;
        f = (const float *)(dc->push + fl->offset);
        if (strcmp(fl->name, "pc0_m0") == 0) {
            sx = f[0]; sy = f[1]; have_s = 1;
        } else if (strcmp(fl->name, "pc8_m1") == 0) {
            tx = f[0]; ty = f[1]; have_t = 1;
        }
    }
    if (!have_s || !have_t)
        return -1;
    memset(m, 0, sizeof(m));
    m[0] = sx;
    m[5] = -sy;
    m[12] = tx;
    m[13] = -ty;
    m[15] = 1.0f;
    memcpy(vals, m, sizeof(vals));
    gfx_pack(bs, n, base, unif, "uMVP", vals, 16);
    return 0;
}

static VkResult gpu_draw(vk_command_buffer *cb, vk_draw_ctx *dc,
                         uint32_t vertexCount, uint32_t firstVertex,
                         uint32_t instanceCount, uint32_t firstInstance,
                         const uint32_t *index_data, VkIndexType index_type)
{
    vk_pipeline *p = dc->pipeline;
    gpu_pipeline *gp;
    vk_image *cim;
    void *fb_host;
    float *attr = NULL, *attr2 = NULL;
    uint32_t attr2_stride = 0;
    int fast_color = 0, fast_imgui = 0;
    uint32_t *unif = NULL;
    vk_gfx_tex tex[VKCLIENT_MAX_TEX];
    VkViewport vp;
    uint32_t cbpp, rt_w, rt_h, canvas_w, fb_stride, ntris, nverts, astride;
    uint32_t num_unif, ntex = 0, k, j, cull, frontcw, fbswz, blend_mode = 0, clear_rgba = 0;
    int bgra, depth_on, have_depth, first_frame = 0;
    float lox, loy, hix, hiy;
    int cx0, cy0, cx1, cy1, scx, scy, scw, sch;
    float clear_z = 1.0f;
    int32_t rc;

#define GFX_CPU() do { free(unif); \
        return cpu_draw(cb, dc, vertexCount, firstVertex, instanceCount, \
                        firstInstance, index_data, index_type); } while (0)

    if (!p)
        GFX_CPU();   /* cpu_draw replays a deferred pass clear before erroring */

    /* ---- static eligibility gate (pipeline + draw state) ---- */
    if (p->bind_point != VK_PIPELINE_BIND_POINT_GRAPHICS)  GFX_CPU();
    if (p->topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST) GFX_CPU();
    if (instanceCount != 1u)                               GFX_CPU();
    if (p->rasterizer_discard)                             GFX_CPU();
    if (p->blend_enable) {
        /* Only ImGui's canonical SRC_ALPHA/ONE_MINUS_SRC_ALPHA (colour) +
         * ONE/ONE_MINUS_SRC_ALPHA (alpha), both ADD, maps to raster kernel
         * blend mode 1; any other factor/op combination still declines to the
         * (correct) CPU replay. */
        if (p->color_op  == VK_BLEND_OP_ADD &&
            p->src_color == VK_BLEND_FACTOR_SRC_ALPHA &&
            p->dst_color == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA &&
            p->alpha_op  == VK_BLEND_OP_ADD &&
            p->src_alpha == VK_BLEND_FACTOR_ONE &&
            p->dst_alpha == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA)
            blend_mode = 1u;
        else
            GFX_CPU();
    }

    /* single RGBA8/BGRA8 colour attachment (the only formats the kernel packs) */
    if (dc->num_color != 1u || !dc->color[0] || !dc->color[0]->image)
        GFX_CPU();
    cim = dc->color[0]->image;
    if (cim->format != VK_FORMAT_R8G8B8A8_UNORM && cim->format != VK_FORMAT_R8G8B8A8_SRGB &&
        cim->format != VK_FORMAT_B8G8R8A8_UNORM && cim->format != VK_FORMAT_B8G8R8A8_SRGB)
        GFX_CPU();
    bgra = (cim->format == VK_FORMAT_B8G8R8A8_UNORM ||
            cim->format == VK_FORMAT_B8G8R8A8_SRGB) ? 1 : 0;
    fbswz = bgra ? 1u : 0u;   /* kernel fb byte order selector */

    cbpp = cim->bpp ? cim->bpp : vk_format_bpp(cim->format);
    if (cbpp != 4u)            GFX_CPU();
    fb_host = vk_image_ptr(cim);
    if (!fb_host)              GFX_CPU();

    /* render-target size (setup_rt semantics: image extent, overridden by the
     * recorded rt size); host row pitch is cbpp * image width, matching the CPU
     * rasterizer's cpitch so both address the attachment identically. */
    rt_w = cim->extent.width;
    rt_h = cim->extent.height;
    if (dc->rt_width)  rt_w = dc->rt_width;
    if (dc->rt_height) rt_h = dc->rt_height;
    if (!rt_w || !rt_h)        GFX_CPU();
    fb_stride = cim->row_pitch ? cim->row_pitch : cbpp * cim->extent.width;
    if (fb_stride < rt_w * 4u) GFX_CPU();
    /* Adreno needs a 64-byte framebuffer pitch even for the first-frame clear.
     * Render non-aligned logical widths into a wider staging canvas instead of
     * letting the daemon decline the whole draw to the CPU rasterizer. */
    canvas_w = vk_gfx_canvas_width(rt_w);
    if (canvas_w < rt_w) GFX_CPU();

    /* depth: the kernel arbitrates strict LESS + write, or is off.  A depth
     * attachment the CPU would actually test against (depth_test_enable && a
     * resident depth image) must be LESS + write to offload; anything else
     * declines.  depth_test_enable with NO attachment is a no-op on the CPU too,
     * so it maps to the kernel's depth-off path. */
    have_depth = (dc->depth && dc->depth->image &&
                  vk_image_ptr(dc->depth->image)) ? 1 : 0;
    depth_on = (p->depth_test_enable && have_depth) ? 1 : 0;
    if (depth_on && (p->depth_compare != VK_COMPARE_OP_LESS || !p->depth_write_enable))
        GFX_CPU();

    /* triangle count: the CPU draws floor(vertexCount/3) triangles, ignoring a
     * trailing partial, so stage exactly ntris*3 vertices. */
    ntris = vertexCount / 3u;
    if (ntris == 0u)           GFX_CPU();   /* nothing to draw (CPU is a no-op) */
    nverts = ntris * 3u;
    if (nverts > VKCLIENT_MAX_VERTS) GFX_CPU();

    /* ---- viewport + scissor -> the kernel's integer clip rect ----
     * The kernel clamps its bbox to the render target and (when enabled) to
     * uScissor, but NOT to a viewport sub-rect, so uScissor carries the
     * intersection of the viewport and the user scissor to reproduce the CPU's
     * clamp.  A full-target rect disables the kernel scissor (fast path).
     * Computed before either prepare because the fullscreen route's coverage
     * proof depends on it. */
    vp = dc->has_vp ? dc->vp
                    : (VkViewport){ 0.0f, 0.0f, (float)rt_w, (float)rt_h, 0.0f, 1.0f };
    lox = vp.x;               loy = vp.y;
    hix = vp.x + vp.width;    hiy = vp.y + vp.height;
    if (dc->has_sc) {
        float sx0 = (float)dc->sc.offset.x, sy0 = (float)dc->sc.offset.y;
        float sx1 = sx0 + (float)dc->sc.extent.width;
        float sy1 = sy0 + (float)dc->sc.extent.height;
        if (sx0 > lox) lox = sx0;
        if (sy0 > loy) loy = sy0;
        if (sx1 < hix) hix = sx1;
        if (sy1 < hiy) hiy = sy1;
    }
    cx0 = (int)floorf(lox); if (cx0 < 0) cx0 = 0;
    cy0 = (int)floorf(loy); if (cy0 < 0) cy0 = 0;
    cx1 = (int)ceilf(hix);  if (cx1 > (int)rt_w) cx1 = (int)rt_w;
    cy1 = (int)ceilf(hiy);  if (cy1 > (int)rt_h) cy1 = (int)rt_h;
    if (cx1 <= cx0 || cy1 <= cy0)
        GFX_CPU();   /* empty clip: CPU draws nothing too, but its replay of a
                      * deferred pass clear (vk_clear_deferred) must still run */
    if (cx0 <= 0 && cy0 <= 0 && cx1 >= (int)rt_w && cy1 >= (int)rt_h) {
        scx = scy = scw = sch = 0;   /* covers the target: disable kernel scissor */
    } else {
        scx = cx0; scy = cy0; scw = cx1 - cx0; sch = cy1 - cy0;
    }

    gp = gpu_pipeline_get(p);
    if (!gp)
        GFX_CPU();

    /* ---- fullscreen (pixel-parallel compute, geom_kind 0) route ----------
     * The portablegl twin of pgl_g3d_shader.c's fullscreen branch: when the FS
     * output is a pure function of gl_FragCoord.xy (gfx_fs_gate) AND this draw
     * provably rasterises every pixel of the render target with no depth test,
     * no blend and no culling (gfx_fs_coverage), the whole draw collapses to ONE
     * compute kernel with one invocation per pixel.  That is the route the
     * OpenGL tuner takes on Adreno, and it removes both the fixed per-triangle
     * raster tax and the ~5.5x body penalty of the cooperative
     * one-workgroup-per-triangle shape the textured FS otherwise forces.
     *
     * Any decline (gate, coverage, compile, upload, texture, uniform, daemon)
     * simply falls through to the two-pass rasterizer below, so this can only
     * ever add speed, never change pixels. */
    if (depth_on == 0 && blend_mode == 0u &&
        p->cull_mode == VK_CULL_MODE_NONE &&
        scx == 0 && scy == 0 && scw == 0 && sch == 0 &&
        gfx_fs_gate(p, gp)) {
        uint64_t ckey = gfx_fs_cov_key(p, dc, &vp, nverts, firstVertex,
                                       firstInstance, index_data, rt_w, rt_h);
        int cov = 0;
        if (ckey != 0) {
            if (gp->cov_valid && gp->cov_key == ckey) {
                cov = gp->cov_ok;
            } else {
                cov = gfx_fs_coverage(p, dc, &vp, nverts, firstVertex,
                                      firstInstance, index_data, rt_w, rt_h);
                gp->cov_valid = 1;
                gp->cov_key   = ckey;
                gp->cov_ok    = cov;
                if (!cov)
                    fprintf(stderr, "vulkan-gpu: fullscreen coverage NOT proven "
                                    "(nverts=%u target=%ux%u): using the geom route\n",
                            nverts, rt_w, rt_h);
            }
        }
        if (cov) {
            gpu_build_fs(p, gp);
            if (gp->fs_ok && gfx_resolve_tex(dc, &gp->fslayout, tex, &ntex) == 0) {
                uint32_t fs_unif_n = gp->fs_dwords;
                uint32_t *fs_unif = NULL;
                int pack_ok = 1;
                if (fs_unif_n > 0u) {
                    uint32_t v4[4];
                    fs_unif = (uint32_t *)calloc(fs_unif_n, sizeof(uint32_t));
                    if (!fs_unif) {
                        pack_ok = 0;
                    } else {
                        /* uViewportWH is the CANVAS extent, not the logical one:
                         * the daemon derives its grid from the padded canvas width
                         * and the kernel guards on these bounds, so the padding
                         * columns are written too and nothing outside is. */
                        v4[0] = gfx_f2u((float)canvas_w);
                        v4[1] = gfx_f2u((float)rt_h);
                        gfx_pack(gp->fs_bindings, gp->nfs_bindings, 0, fs_unif,
                                 "uViewportWH", v4, 2);
                        v4[0] = canvas_w;
                        gfx_pack(gp->fs_bindings, gp->nfs_bindings, 0, fs_unif,
                                 "uFbStride", v4, 1);
                        v4[0] = fbswz;
                        gfx_pack(gp->fs_bindings, gp->nfs_bindings, 0, fs_unif,
                                 "uFbSwizzle", v4, 1);
                        if (gfx_pack_flat(dc, &gp->fslayout, gp->fs_bindings,
                                          gp->nfs_bindings, 0, fs_unif) != 0)
                            pack_ok = 0;
                    }
                }
                if (pack_ok) {
                    /* The daemon ignores the geometry request entirely for
                     * is_geom == 0 (only nverts / pos.w == nverts are validated
                     * upstream), so a 1-float dummy stream carries the real vertex
                     * count and nothing else. */
                    float *fs_attr = (float *)vk_gfx_attr_stage(nverts, 1u);
                    if (fs_attr) {
                        /* first_frame = 1: skip the host->canvas staging.  Safe
                         * because the gate proved there is no discard and the
                         * kernel writes every canvas pixel, so no stale canvas
                         * content can survive. */
                        rc = vk_gfx_draw(gp->fs_handle, fb_host, rt_w, rt_h, fb_stride,
                                         (cim->mem && cim->mem->gfx_shm > 0) ? cim->mem->gfx_shm : 0,
                                         fs_attr, nverts, 1u,
                                         NULL, 0u,
                                         fs_unif, fs_unif_n,
                                         1 /*first_frame*/, 0u, 1.0f,
                                         ntex ? tex : NULL, ntex, 0,
                                         0, 0, 0, 0);
                        free(fs_unif);
                        if (rc == VKCLIENT_OK)
                            return VK_SUCCESS;
                        fprintf(stderr, "vulkan-gpu: fullscreen draw rc=%d (handle=%d "
                                        "nverts=%u unif=%u tex=%u): replaying on the CPU\n",
                                (int)rc, (int)gp->fs_handle, nverts, fs_unif_n, ntex);
                        return cpu_draw(cb, dc, vertexCount, firstVertex,
                                        instanceCount, firstInstance,
                                        index_data, index_type);
                    }
                }
                free(fs_unif);
            }
        }
    }

    /* ---- lazily generate + compile + upload the two geom kernels ---- */
    gpu_build_geom(p, gp);
    if (!gp->gfx || gp->handle < 0)
        GFX_CPU();
    /* Apple9 ordered depth/colour kernel (kind 6): the depth prepass arbitrates
     * depth and the colour pass filters by it, so a draw without a depth
     * attachment (depth mapped to off) would let overlapping triangles race on
     * the framebuffer -> stay on the CPU. */
    if (gp->geom_kind == 6u && !depth_on)
        GFX_CPU();

    fast_color = gfx_fast_color_layout(&gp->glayout);
    fast_imgui = gfx_fast_imgui_layout(&gp->glayout);
    if ((fast_color || fast_imgui) && !bgra)
        GFX_CPU();
    fast_color = fast_color && bgra;

    /* an indexed draw re-bases vertices to 0..n-1 in the staged stream, so a VS
     * that reads gl_VertexID would see the wrong index; decline it (the CPU path
     * resolves index_data faithfully). */
    if (index_data && gp->glayout.uses_vertex_id)
        GFX_CPU();

    /* ---- clear / first_frame decision ---- */
    if (depth_on) {
        uint8_t r8, g8, b8, a8;
        /* the private z canvas is only cleared by the frame's first GPU draw
         * (first_frame fill -> depth max), so the pass must have cleared colour
         * (reproduced by the same fill) and depth to 1.0; otherwise decline. */
        if (!dc->gfx_color_clear || !dc->gfx_depth_clear ||
            !(dc->gfx_clear_depth >= 1.0f))
            GFX_CPU();
        first_frame = dc->gfx_first_draw ? 1 : 0;
        /* Encode the clear colour for the daemon's fb fill: it writes
         * swap_RB(clear_rgba), which must equal the kernel's fb word for the
         * clear colour, i.e. clear_rgba is the OPPOSITE swizzle of the fb. */
        r8 = gfx_u8(dc->gfx_clear_color[0]);
        g8 = gfx_u8(dc->gfx_clear_color[1]);
        b8 = gfx_u8(dc->gfx_clear_color[2]);
        a8 = gfx_u8(dc->gfx_clear_color[3]);
        clear_rgba = bgra ? (((uint32_t)a8 << 24) | ((uint32_t)b8 << 16) |
                             ((uint32_t)g8 << 8)  |  (uint32_t)r8)
                          : (((uint32_t)a8 << 24) | ((uint32_t)r8 << 16) |
                             ((uint32_t)g8 << 8)  |  (uint32_t)b8);
    } else if (dc->gfx_first_draw && dc->gfx_color_clear) {
        /* Depth-off first draw of a colour-CLEAR pass: the executor defers the
         * host clear of a colour-only pass into this fill (gfx_can_defer_clear),
         * so the daemon GPU-clears the canvas to the pass's clear colour rather
         * than staging host pixels that were never written.  When the host clear
         * DID run (a depth attachment kept the pass non-deferrable), re-clearing
         * to the identical value changes no pixel.  The private z canvas fill is
         * irrelevant here: the kernel runs with uDepthFunc off. */
        uint8_t r8 = gfx_u8(dc->gfx_clear_color[0]);
        uint8_t g8 = gfx_u8(dc->gfx_clear_color[1]);
        uint8_t b8 = gfx_u8(dc->gfx_clear_color[2]);
        uint8_t a8 = gfx_u8(dc->gfx_clear_color[3]);
        first_frame = 1;
        clear_rgba = bgra ? (((uint32_t)a8 << 24) | ((uint32_t)b8 << 16) |
                             ((uint32_t)g8 << 8)  | (uint32_t)r8)
                          : (((uint32_t)a8 << 24) | ((uint32_t)r8 << 16) |
                             ((uint32_t)g8 << 8)  | (uint32_t)b8);
    }

    /* ---- gather directly into the persistent GPU attribute canvas ----
     * Resolve each VS input's pipeline binding once, not once per vertex.  The
     * gathered stream is already the vkclient draw canvas, so there is no
     * temporary heap allocation or second nverts*astride copy before dispatch. */
    astride = gp->glayout.attr_stride ? gp->glayout.attr_stride : 1u;
    attr = (float *)vk_gfx_attr_stage(nverts, astride);
    if (!attr)
        GFX_CPU();
    if (fast_color) {
        attr2 = (float *)vk_gfx_attr2_stage(nverts, 4u);
        if (!attr2)
            GFX_CPU();
        attr2_stride = 4u;
    }
    {
        typedef struct {
            const uint8_t *base;
            uint32_t stride, offset, comps, loc;
            VkFormat format;
        } gfx_attr_plan;
        uint32_t nattrs = (uint32_t)gp->glayout.num_attrs;
        gfx_attr_plan plans[nattrs ? nattrs : 1u];

        for (j = 0; j < nattrs; j++) {
            const spirv_geom_slot *sl = &gp->glayout.attrs[j];
            const vk_vertex_attr *va = NULL;
            uint32_t a, bb;
            memset(&plans[j], 0, sizeof(plans[j]));
            plans[j].loc = sl->location;
            plans[j].offset = sl->offset;
            plans[j].comps = sl->comps > 4u ? 4u : sl->comps;
            for (a = 0; a < p->num_vtx_attrs; a++)
                if (p->vtx_attrs[a].location == sl->location) {
                    va = &p->vtx_attrs[a];
                    break;
                }
            if (!va || va->binding >= VK_MAX_VERTEX_BINDINGS ||
                !dc->vb[va->binding])
                continue;   /* unwritten/unbound input stays zero */
            for (bb = 0; bb < p->num_vtx_bindings; bb++) {
                if (p->vtx_bindings[bb].binding != va->binding)
                    continue;
                if (p->vtx_bindings[bb].rate != VK_VERTEX_INPUT_RATE_VERTEX)
                    GFX_CPU();   /* per-instance needs gl_InstanceID */
                plans[j].stride = p->vtx_bindings[bb].stride;
                break;
            }
            plans[j].base = (const uint8_t *)vk_buffer_ptr(dc->vb[va->binding]);
            if (!plans[j].base)
                continue;
            plans[j].base += dc->vb_off[va->binding] + va->offset;
            plans[j].format = va->format;
        }

        if (fast_color) {
            const gfx_attr_plan *ppos = NULL, *pcol = NULL;
            float *dpos = attr, *dcol = attr2;
            for (j = 0; j < nattrs; j++) {
                if (plans[j].loc == 0u) ppos = &plans[j];
                else if (plans[j].loc == 1u) pcol = &plans[j];
            }
            if (!ppos || !pcol || !ppos->base || !pcol->base ||
                ppos->format != VK_FORMAT_R32G32B32A32_SFLOAT ||
                pcol->format != VK_FORMAT_R32G32B32A32_SFLOAT ||
                ppos->comps != 4u || pcol->comps != 4u)
                GFX_CPU();
            for (k = 0; k < nverts; k++) {
                uint32_t vi = index_data ? index_data[k] : (firstVertex + k);
                memcpy(dpos, ppos->base + (size_t)vi * ppos->stride, 12u);
                memcpy(dcol, pcol->base + (size_t)vi * pcol->stride, 16u);
                dpos += 3u;
                dcol += 4u;
            }
        } else if (fast_imgui) {
            const gfx_attr_plan *pa[3] = { NULL, NULL, NULL };
            for (j = 0; j < nattrs; j++)
                if (plans[j].loc < 3u)
                    pa[plans[j].loc] = &plans[j];
            for (k = 0; k < nverts; k++) {
                uint32_t vi = index_data ? index_data[k] : (firstVertex + k);
                float *dst = attr + (size_t)k * 10u;
                float v[4];
                memset(v, 0, sizeof(v));
                if (pa[0] && pa[0]->base)
                    gfx_decode_attr(pa[0]->format,
                        pa[0]->base + (size_t)vi * pa[0]->stride, v);
                dst[0] = v[0]; dst[1] = v[1]; dst[2] = 0.0f;
                memset(v, 0, sizeof(v));
                if (pa[1] && pa[1]->base)
                    gfx_decode_attr(pa[1]->format,
                        pa[1]->base + (size_t)vi * pa[1]->stride, v);
                dst[3] = v[0]; dst[4] = v[1];
                memset(v, 0, sizeof(v));
                if (pa[2] && pa[2]->base)
                    gfx_decode_attr(pa[2]->format,
                        pa[2]->base + (size_t)vi * pa[2]->stride, v);
                dst[5] = v[0]; dst[6] = v[1]; dst[7] = v[2]; dst[8] = v[3];
                dst[9] = 0.0f;
            }
        } else {
            /* Clear only genuinely unwritten/gapped locations; a fully covered
             * draw (including vkteapot) skips the nverts*astride memset entirely. */
            {
                uint32_t off;
                int need_zero = 0;
                for (off = 0; off < astride && !need_zero; off++) {
                    uint32_t covered = 0;
                    for (j = 0; j < nattrs; j++) {
                        if (plans[j].base && off >= plans[j].offset &&
                            off < plans[j].offset + plans[j].comps) {
                            covered = 1;
                            break;
                        }
                    }
                    if (!covered)
                        need_zero = 1;
                }
                if (need_zero)
                    memset(attr, 0, (size_t)nverts * astride * sizeof(float));
            }

            for (j = 0; j < nattrs; j++) {
                const gfx_attr_plan *pl = &plans[j];
                float *dst = attr + pl->offset;
                const uint8_t *src;
                if (!pl->base)
                    continue;
                if (!index_data) {
                    src = pl->base + (size_t)firstVertex * pl->stride;
                    if (pl->format == VK_FORMAT_R32G32B32A32_SFLOAT &&
                        pl->comps == 4u) {
                        for (k = 0; k < nverts; k++) {
                            /* one 16-byte store: uncached staging shm is far cheaper
                             * per wide transaction than four scalar stores */
                            memcpy(dst, src, 16u);
                            src += pl->stride;
                            dst += astride;
                        }
                    } else {
                        for (k = 0; k < nverts; k++) {
                            float v[4];
                            uint32_t a;
                            gfx_decode_attr(pl->format, src, v);
                            for (a = 0; a < pl->comps; a++)
                                dst[a] = v[a];
                            src += pl->stride;
                            dst += astride;
                        }
                    }
                } else if (pl->format == VK_FORMAT_R32G32B32A32_SFLOAT &&
                           pl->comps == 4u) {
                    for (k = 0; k < nverts; k++) {
                        const uint8_t *ip = pl->base +
                            (size_t)index_data[k] * pl->stride;
                        memcpy(dst, ip, 16u);
                        dst += astride;
                    }
                } else {
                    for (k = 0; k < nverts; k++) {
                        float v[4];
                        uint32_t a;
                        src = pl->base + (size_t)index_data[k] * pl->stride;
                        gfx_decode_attr(pl->format, src, v);
                        for (a = 0; a < pl->comps; a++)
                            dst[a] = v[a];
                        dst += astride;
                    }
                }
            }
        }
    }
    /* ---- resolve the FS combined-image samplers into TMU textures ----
     * Shared with the fullscreen route (gfx_resolve_tex): the staging slot is the
     * DENSE a6xx texture_index, and a unit the kernel samples but the draw left
     * unbound declines to the CPU rather than letting the daemon read an
     * unbound TMU. */
    if (gfx_resolve_tex(dc, &gp->glayout, tex, &ntex) != 0)
        GFX_CPU();
    if (fast_imgui && ntex == 0u)
        GFX_CPU();

    /* ---- pack the per-draw uniform blob [xform | raster] ---- */
    num_unif = gp->xf_dwords + gp->rs_dwords;
    if (num_unif > 0u) {
        uint32_t v4[4], rb = gp->xf_dwords;
        unif = (uint32_t *)calloc(num_unif, sizeof(uint32_t));
        if (!unif)
            GFX_CPU();
        /* pass 1 xform uniforms */
        v4[0] = gfx_f2u(vp.x); v4[1] = gfx_f2u(vp.y);
        v4[2] = gfx_f2u(vp.width * 0.5f); v4[3] = gfx_f2u(vp.height * 0.5f);
        gfx_pack(gp->xf_bindings, gp->nxf_bindings, 0, unif, "uVpOffsetScale", v4, 4);
        v4[0] = gfx_f2u(vp.minDepth); v4[1] = gfx_f2u(vp.maxDepth - vp.minDepth);
        gfx_pack(gp->xf_bindings, gp->nxf_bindings, 0, unif, "uVpDepth", v4, 2);
        v4[0] = nverts;
        gfx_pack(gp->xf_bindings, gp->nxf_bindings, 0, unif, "uVertCount", v4, 1);
        v4[0] = index_data ? 0u : firstVertex;   /* gl_VertexID base */
        gfx_pack(gp->xf_bindings, gp->nxf_bindings, 0, unif, "uVertexBase", v4, 1);
        v4[0] = gfx_f2u((float)rt_w); v4[1] = gfx_f2u((float)rt_h);
        gfx_pack(gp->xf_bindings, gp->nxf_bindings, 0, unif, "uViewportWH", v4, 2);
        v4[0] = 1u;
        gfx_pack(gp->xf_bindings, gp->nxf_bindings, 0, unif, "uColAlpha", v4, 1);
        if (fast_color) {
            if (gfx_pack_mvp_ubo(dc, &gp->glayout, gp->xf_bindings,
                                 gp->nxf_bindings, 0, unif) != 0)
                GFX_CPU();
        } else if (fast_imgui) {
            if (gfx_pack_imgui_mvp(dc, &gp->glayout, gp->xf_bindings,
                                   gp->nxf_bindings, 0, unif) != 0)
                GFX_CPU();
        }
        /* pass 2 raster uniforms (offset by the xform region) */
        v4[0] = gfx_f2u((float)rt_w); v4[1] = gfx_f2u((float)rt_h);
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uViewportWH", v4, 2);
        v4[0] = canvas_w;
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uFbStride", v4, 1);
        v4[0] = 0u;
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uTriFirst", v4, 1);
        v4[0] = ntris;
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uTriCount", v4, 1);
        v4[0] = (uint32_t)scx; v4[1] = (uint32_t)scy;
        v4[2] = (uint32_t)scw; v4[3] = (uint32_t)sch;
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uScissor", v4, 4);
        /* pixel-owned raster: framebuffer origin of the launch window (the
         * daemon's grid starts at 0 inside the window); other shapes do not
         * reflect this name and gfx_pack skips it */
        v4[0] = (uint32_t)scx; v4[1] = (uint32_t)scy;
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uDispatchOffset", v4, 2);
        v4[0] = depth_on ? 1u : 0u;
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uDepthFunc", v4, 1);
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uDepthWrite", v4, 1);
        cull = (uint32_t)p->cull_mode & 3u;   /* NONE/FRONT/BACK/BOTH == 0/1/2/3 */
        v4[0] = cull;
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uCullMode", v4, 1);
        frontcw = (p->front_face == VK_FRONT_FACE_CLOCKWISE) ? 1u : 0u;
        v4[0] = frontcw;
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uFrontCW", v4, 1);
        v4[0] = blend_mode;
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uBlendMode", v4, 1);
        v4[0] = 0u;   /* cull_mode is NONE on the fast colour/tile paths */
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uCullSign", v4, 1);
        v4[0] = fbswz;
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uFbSwizzle", v4, 1);
        /* ordered depth/colour raster: pass selector, 0 = depth prepass (the
         * daemon patches the colour pass copy to 1); absent elsewhere */
        v4[0] = 0u;
        gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uPass", v4, 1);
        if (fast_imgui && ntex > 0u) {
            v4[0] = tex[0].w;
            gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uTexW", v4, 1);
            v4[0] = tex[0].h;
            gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, "uTexH", v4, 1);
        }
        /* soft-texture raster (SPIRV_GEOM_SOFT_TEX): per-unit geometry of the
         * SSBO-backed textures; names absent from this kernel are skipped */
        for (j = 0; j < ntex; j++) {
            char tnm[16];
            snprintf(tnm, sizeof tnm, "uTexW%u", j);
            v4[0] = tex[j].w;
            gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, tnm, v4, 1);
            snprintf(tnm, sizeof tnm, "uTexH%u", j);
            v4[0] = tex[j].h;
            gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, tnm, v4, 1);
            snprintf(tnm, sizeof tnm, "uTexLin%u", j);
            v4[0] = tex[j].linear;
            gfx_pack(gp->rs_bindings, gp->nrs_bindings, rb, unif, tnm, v4, 1);
        }
        /* user UBO / push-constant members (flattened by the transpiler): read
         * each from its bound host buffer / the push snapshot and write it into
         * the stage region that reflects it (a name only one stage reflects lands
         * there and the other call skips it).  A member dead-stripped from both
         * stages needs no value; a reflected one whose source is missing declines
         * to the CPU rather than feeding the kernel garbage. */
        if (gfx_pack_flat(dc, &gp->glayout, gp->xf_bindings, gp->nxf_bindings,
                          0, unif) != 0)
            GFX_CPU();
        if (gfx_pack_flat(dc, &gp->glayout, gp->rs_bindings, gp->nrs_bindings,
                          rb, unif) != 0)
            GFX_CPU();
    }

    /* ---- dispatch the two passes over the g2dd PGL verbs ---- */
    rc = vk_gfx_draw(gp->handle, fb_host, rt_w, rt_h, fb_stride,
                     (cim->mem && cim->mem->gfx_shm > 0) ? cim->mem->gfx_shm : 0,
                     attr, nverts, astride, attr2, attr2_stride, unif, num_unif,
                     first_frame, clear_rgba, clear_z,
                     ntex ? tex : NULL, ntex, fast_imgui ? 1 : 0,
                     scx, scy, scw, sch);
    free(unif);
#undef GFX_CPU

    if (rc == VKCLIENT_OK)
        return VK_SUCCESS;
    /* No device-wide failure latch: a declined/failed GPU draw replays on the
     * CPU rasterizer (correct pixels); a later draw may retry the GPU.  Terminal
     * staging was abandoned inside vkclient exactly like vk_kernel_dispatch. */
    return cpu_draw(cb, dc, vertexCount, firstVertex,
                    instanceCount, firstInstance, index_data, index_type);
}

/* ---- backend: pipeline release ------------------------------------------- */

static void gpu_pipeline_free(vk_pipeline *p)
{
    gpu_pipeline *gp;

    if (!p)
        return;
    gp = (gpu_pipeline *)p->backend_data;
    if (gp) {
        if (gp->handle >= 0)
            vk_program_free(gp->handle);
        if (gp->fs_handle >= 0)
            vk_program_free(gp->fs_handle);
        free(gp->bindings);
        free(gp->xf_bindings);
        free(gp->rs_bindings);
        free(gp->fs_bindings);
        free(gp);
    }
    p->backend_data = NULL;
}

/* ---- backend: did this pipeline really run on the GPU? ------------------- */

/* gpu_prepare()/gpu_build_geom()/gpu_build_fs() run lazily on a pipeline's first
 * launch, so this answers 0 until then; afterwards it reports whether the
 * transpiler accepted the pipeline or declined it to the CPU interpreter.
 * vkGetPipelineGpuActiveEWOK() exposes it to apps, which need a truthful
 * renderer label: VkPhysicalDeviceProperties::deviceType only says a GPU
 * back-end exists, not that this pipeline's shaders were accepted. */
static int gpu_pipeline_hw_active(vk_pipeline *p)
{
    gpu_pipeline *gp;

    if (!p)
        return 0;
    gp = (gpu_pipeline *)p->backend_data;
    if (!gp)
        return 0;
    /* Compute: gpu_prepare ran and did not decline.  Graphics: either lazily
     * built program reached the daemon -- the two-pass geom pair or the
     * fullscreen compute kernel.  The two graphics builders deliberately do NOT
     * set `prepared` (that flag belongs to the compute prepare, whose decline
     * latches cpu_fallback), so they must be reported here or a GPU-rendered
     * graphics pipeline would answer 0. */
    if (gp->prepared && !gp->cpu_fallback)
        return 1;
    if (gp->gfx && gp->handle >= 0)
        return 1;
    if (gp->fs_ok && gp->fs_handle >= 0)
        return 1;
    return 0;
}

/* ---- the vtable ---------------------------------------------------------- */
const vk_device_backend vk_backend_gpu = {
    "gpu",
    gpu_dispatch,
    gpu_draw,
    gpu_pipeline_free,
    gpu_pipeline_hw_active
};
