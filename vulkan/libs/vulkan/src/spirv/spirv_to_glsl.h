/*
 * spirv_to_glsl.h - the SPIR-V -> GLSL-ES-3.10 transpiler used by the GPU device
 * backend (the `clc_to_glsl` analog for Vulkan).  It converts one parsed entry
 * point of a spirv_module into a verbatim shader source string the on-device
 * mesa compiler accepts: a compute entry through pglc_compile_compute_raw(), a
 * vertex+fragment pair through pglc_compile_glsl().
 *
 * The GPU subset is deliberately narrower than the software interpreter's, and
 * declining is always safe (it can only cost speed, never correctness): the
 * transpiler returns NULL with a short reason whenever it meets a construct it
 * cannot faithfully express, and the caller then runs the shader on the software
 * device.  Concretely it covers:
 *   - float/int/uint/bool scalars and 2/3/4-vectors plus square float matrices;
 *   - StorageBuffer (SSBO) descriptor resources, images and combined samplers;
 *   - the Vulkan built-in interface (GlobalInvocationId & friends for compute,
 *     VertexIndex/InstanceIndex for vertex, FragCoord/FrontFacing for fragment)
 *     mapped straight onto the matching GLSL built-ins, and location in/outs;
 *   - scalar/vector/matrix arithmetic, comparison, logic, conversion, select,
 *     composite construct/extract/insert/shuffle, load/store through simple
 *     access chains, structured if/else and while control flow (out-of-SSA phi
 *     lowering), and the common GLSL.std.450 extended instructions.
 * It DECLINES: function calls, switch, atomics, barriers, workgroup shared
 * memory, irregular control flow, and any opcode/type outside the list above.
 *
 * Uniform (UBO) and PushConstant resources are handled per mode.  The
 * single-entry spirv_to_glsl() path (a raw compute / VS / FS shader) still
 * declines them.  The two-pass kernel generator spirv_to_geom_kernels() instead
 * FLATTENS each scalar/vector/contiguous-matrix member of a set-0 UBO or of the
 * push-constant block into a standalone default-block uniform, recording it in
 * spirv_glsl_flat so the GPU backend can fill the reflected blob slot per draw;
 * nested structs, arrays, non-set-0 UBOs and non-contiguous matrices are
 * declined.
 */
#ifndef VULKAN_SPIRV_TO_GLSL_H
#define VULKAN_SPIRV_TO_GLSL_H

#include "spirv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* V3D 7.1 compute exposes exactly four SSBO binding points (the same limit
 * clc_to_glsl documents).  A compute entry referencing more storage buffers is
 * declined so it stays on the software device. */
#define SPIRV_GLSL_MAX_SSBO 4

/* Maximum number of UBO / push-constant members one entry flattens into
 * default-block uniforms (see spirv_glsl_flat). */
#define SPIRV_MAX_FLAT 32

/* One Uniform-buffer (UBO) or push-constant struct member that the transpiler
 * FLATTENED into a standalone default-block uniform, because the V3D uniform
 * blob reflects loose uniforms by name (a mat4 member is one 16-component slot).
 * The GPU backend fills it per draw: it reads `comps` 32-bit words from the
 * bound buffer (a UBO, at descriptor set/binding) or from the push-constant
 * snapshot at byte `offset`, and writes them into the reflected blob slot named
 * `name`.  The byte offset is taken verbatim from the SPIR-V Offset decoration,
 * so it matches exactly what the software interpreter reads.  `var`/`member`
 * are transient (the transpiler's access-chain resolver keys on them); the
 * backend uses only name/set/binding/offset/comps/is_push. */
typedef struct spirv_glsl_flat {
    char     name[32];   /* emitted default-block uniform name                */
    uint32_t set;        /* UBO descriptor set (ignored when is_push)         */
    uint32_t binding;    /* UBO descriptor binding                            */
    uint32_t offset;     /* member byte offset within the block               */
    uint32_t comps;      /* 32-bit components in the blob (mat4 = 16)         */
    uint8_t  is_push;    /* 1 = push-constant block, 0 = uniform buffer       */
    uint32_t var;        /* OpVariable id of the block (access-chain resolve) */
    uint32_t member;     /* struct member index                               */
} spirv_glsl_flat;

/* One descriptor resource as realised in the emitted GLSL.  The GPU backend
 * uses `binding` (the flattened GLSL binding point) plus `set`/`binding_src`
 * (the original Vulkan descriptor coordinates) to bind the right buffer/image. */
typedef struct spirv_glsl_binding {
    uint32_t       set;          /* Vulkan descriptor set                    */
    uint32_t       binding_src;  /* Vulkan binding within the set            */
    spirv_res_kind kind;
    uint32_t       binding;      /* flattened GLSL binding point             */
    char           name[32];     /* GLSL block/variable name                 */
} spirv_glsl_binding;

/* Everything the GPU backend needs to drive a transpiled entry point. */
typedef struct spirv_glsl_info {
    uint32_t exec_model;         /* SPIRV_EXEC_* of the transpiled entry     */
    uint32_t local_size[3];      /* GLCompute workgroup shape (baked)        */
    int      num_bindings;
    spirv_glsl_binding bindings[SPIRV_MAX_BINDINGS];
    /* location interface the backend must wire up (vertex/fragment). */
    int      num_inputs, num_outputs;
    uint32_t in_locations[SPIRV_MAX_LOCATIONS];
    uint32_t out_locations[SPIRV_MAX_LOCATIONS];
    int num_flat;
    spirv_glsl_flat flat[SPIRV_MAX_FLAT];
} spirv_glsl_info;

/* CPU JIT variant: flatten UBO/push members and use location-stable interface
 * names across independently translated vertex/fragment modules. */
char *spirv_to_glsl_cpu(spirv_module *m, const spirv_entry *e,
                       spirv_glsl_info *info, char *err, size_t errsz);

/* Transpile entry point `e` of `m` to GLSL ES 3.10.  On success returns a
 * malloc()ed NUL-terminated source string the caller frees and fills *info; on
 * a declined entry returns NULL and writes a short reason into err (at most
 * errsz-1 chars, NUL-terminated). */
char *spirv_to_glsl(spirv_module *m, const spirv_entry *e,
                    spirv_glsl_info *info, char *err, size_t errsz);

/* ---- geometry-kernel generation mode (raspi5 V3D two-pass rasterizer) -----
 * spirv_to_geom_kernels() turns a Vulkan vertex entry (and an optional
 * fragment entry, possibly from a DIFFERENT spirv_module) into the two GLSL ES
 * 3.10 compute kernels the raspi5 V3D geometry rasterizer dispatches through
 * draw_compute_geom() (the same shape as the hand-written kernels in
 * pglcompiler's geom_raster_cs.h, geom_kind 5):
 *
 *   pass 1 "xform"  - local_size 8x8x1, one invocation per vertex, grid =
 *       ceil(nverts/64).  Reads the per-vertex attribute float stream from the
 *       vattr SSBO (binding 1), runs the user VS body, applies the viewport
 *       transform (uniform uVpOffsetScale/uVpDepth) and writes a packed record
 *       into the vout SSBO (binding 0): [0]=screen_x [1]=screen_y [2]=z(0..1)
 *       [3]=iw(1/w, 0 as the near-plane clip sentinel) [4..7]=reserved, then
 *       every VS output location flattened in the order recorded in
 *       spirv_geom_layout.varyings (offset >= 8).  Record stride (floats) is
 *       vout_stride = 8 + 4*ceil(nvarfloats/4); the per-vertex attribute stride
 *       (floats) is attr_stride.
 *
 *   pass 2 "raster" - the work distribution depends on the FS, mirroring the GL
 *       path's v_tpw = v_tex ? 0 : 256 heuristic.  A NON-TEXTURED (gouraud) FS
 *       uses local_size 16x16, ONE LANE PER TRIANGLE: lane L of workgroup W owns
 *       triangle W*256+L and sweeps its bbox serially (cs_geom_tpw = 256, so the
 *       daemon dispatches ceil(ntris/256) workgroups) -- best for meshes of many
 *       tiny triangles.  A TEXTURED FS (an FS that samples a texture, e.g. imgui)
 *       uses local_size 8x8, ONE WORKGROUP PER TRIANGLE: all 64 lanes cooperatively
 *       tile a single triangle's bbox (cs_geom_tpw = 0, the daemon dispatches ntris
 *       workgroups) -- best for the few huge triangles of a GUI overlay, which the
 *       one-lane shape would serialise onto a single lane.  geom_tpw in the layout
 *       reports which shape was generated so the backend patches cs_geom_tpw.
 *       Bindings: 0 fb(uint[]) 1 vout(float[]) 2 depth(uint[]); fragment
 *       textures stay TMU sampler2D uniforms (they do NOT take an SSBO slot).
 *       The harness reproduces cpu_raster.c pixel-exactly (same edge/barycentric
 *       sign convention, front = area < 0, Vulkan viewport y-down, perspective-
 *       correct interpolation on vout.iw, 24-bit unorm atomicMin depth), injects
 *       the interpolated varyings + gl_FragCoord/gl_FrontFacing into the user FS
 *       body, and packs the FS colour into the fb word.  discard lowers to a
 *       per-pixel skip.
 *
 * ALL render state is uniform-driven (viewport, depth func/write, cull mode +
 * winding, scissor, blend mode, fb component swizzle), so one compiled kernel
 * pair serves any pipeline state inside the supported subset; the GPU backend
 * patches the uniforms per draw.  Everything outside the subset (non-float
 * interface, gl_InstanceID, multiple colour targets, UBO/push-constant, storage
 * buffers in a graphics stage, >4 samplers, a vec3 colour output) DECLINES, so
 * the draw safely stays on the software rasterizer.
 *
 * Returns 0 on success (out->xform and out->raster are malloc()ed source the
 * caller frees, out->layout describes the wire/stream layout); -1 on decline
 * with a short reason in err and out->xform/out->raster left NULL. */
#define SPIRV_GEOM_MAX_SAMPLERS 4

typedef struct spirv_geom_slot {
    uint32_t location;   /* SPIR-V location                                   */
    uint32_t offset;     /* float offset within the per-vertex record         */
    uint32_t comps;      /* component count (1..4)                            */
} spirv_geom_slot;

typedef struct spirv_geom_layout {
    uint32_t attr_stride;        /* floats per vertex in the vattr stream     */
    uint32_t vout_stride;        /* floats per vertex in the vout record      */
    int      num_attrs;          /* VS inputs, in stream order                */
    spirv_geom_slot attrs[SPIRV_MAX_LOCATIONS];
    int      num_varyings;       /* VS outputs (excl. Position), record order  */
    spirv_geom_slot varyings[SPIRV_MAX_LOCATIONS];
    int      num_samplers;       /* FS combined-image samplers (TMU)          */
    uint32_t sampler_set[SPIRV_GEOM_MAX_SAMPLERS];
    uint32_t sampler_binding[SPIRV_GEOM_MAX_SAMPLERS];
    int      uses_vertex_id;     /* VS reads gl_VertexID (gate indexed draws) */
    int      fs_present;         /* 0 => colour = interpolated varying loc 0   */
    /* Raster work distribution for the daemon's cs_geom_tpw: 256 = the
     * ONE-LANE-PER-TRIANGLE shape (a textured-free gouraud mesh: ceil(ntris/256)
     * 16x16 workgroups, one triangle per lane); 0 = the COOPERATIVE one-
     * workgroup-per-triangle shape (a TEXTURED FS such as imgui's font atlas:
     * ntris 8x8 workgroups, all 64 lanes tiling one triangle's bbox).  Mirrors
     * the GL path's v_tpw = v_tex ? 0 : 256 heuristic (pgl_g3d_shader.c). */
    uint32_t geom_tpw;
    /* UBO / push-constant members flattened into default-block uniforms across
     * BOTH stages, de-duplicated by name (a uniform both stages read appears
     * once; the backend writes it into each stage's reflected blob region). */
    int      num_flat;
    spirv_glsl_flat flat[SPIRV_MAX_FLAT];
    /* 1 => this layout describes a FULLSCREEN (pixel-parallel compute, geom_kind
     * 0) kernel rather than the two-pass geometry pair: only num_samplers /
     * sampler_* / num_flat / flat / fs_present are meaningful.  Declared last so
     * adding it changes sizeof(spirv_geom_layout) and invalidates every persisted
     * cache record built by an older back-end. */
    int      fs_route;
} spirv_geom_layout;

typedef struct spirv_geom_kernels {
    char             *xform;     /* pass 1 GLSL source (malloc'd) or NULL      */
    char             *raster;    /* pass 2 GLSL source (malloc'd) or NULL      */
    spirv_geom_layout layout;
} spirv_geom_kernels;

int spirv_to_geom_kernels(spirv_module *vmod, const spirv_entry *vs,
                          spirv_module *fmod, const spirv_entry *fs,
                          spirv_geom_kernels *out, char *err, size_t errsz);

/* spirv_to_geom_kernels() with a raster shape request.
 *
 * Both default raster shapes run the triangles of one draw in parallel and
 * unordered.  That is correct only while a pixel's result does not depend on
 * submission order (opaque colour arbitrated by the depth atomicMin); a BLENDED
 * draw reads the framebuffer, mixes and writes it back per triangle, so
 * overlapping triangles race and the last writer is arbitrary.
 *
 * SPIRV_GEOM_PIXEL_OWNED asks for a third raster shape that has no such race:
 * local_size 16x16 with ONE LANE PER PIXEL.  The raster grid is then the pixel
 * grid of the launch window (ceil(w/16) x ceil(h/16) workgroups) instead of a
 * triangle grid; each tile collects the triangles that can touch it into a
 * shared bitmask and every pixel resolves those in ascending triangle order,
 * keeping colour and depth in locals and writing the framebuffer once.  The
 * per-fragment coverage, depth and blend math is unchanged, so the result is
 * what submitting the triangles one at a time would give.
 *
 * Differences a backend must honour for this shape:
 *   - the kernel declares `uniform ivec2 uDispatchOffset`, the framebuffer
 *     coordinate of the launch window's origin (0,0 for a full-target launch);
 *   - layout.geom_tpw is 256 (the lane count) but does NOT mean triangles per
 *     workgroup; the source carries SPIRV_GEOM_PIXEL_OWNED_MARK so the machine
 *     compiler can tell the grids apart.  Only request it on a backend whose
 *     daemon launches a pixel grid for such a program. */
#define SPIRV_GEOM_PIXEL_OWNED      0x1u
#define SPIRV_GEOM_PIXEL_OWNED_MARK "// pglc_raster:pixel_owned\n"

/* SPIRV_GEOM_SOFT_TEX expresses fragment texture sampling as plain SSBO reads
 * for backends whose machine compiler has no TMU sampling path (apple/m4
 * Apple9 reject nir_instr_type_tex).  Each FS sampler becomes a uint[] SSBO
 * at binding 4+unit holding tightly packed RGBA8 texel words (little-endian
 * memory order: r=w&0xff, g=w>>8, b=w>>16, a=w>>24), and the kernel emits a
 * vkSoftSample<unit>(uv) helper that unpacks and filters them in software:
 * nearest (truncated, matching cpu_raster.c) when uTexLin<unit> == 0,
 * bilinear clamp-to-edge otherwise.  The host packs uTexW<unit>/uTexH<unit>/
 * uTexLin<unit> per draw.  Bindings 0..2 stay fb/vout/depth and binding 3 is
 * the params page on that backend, so at most 3 textures fit under the 8-bit
 * binding/launch-size caps. */
#define SPIRV_GEOM_SOFT_TEX         0x2u

/* SPIRV_GEOM_ORDERED_PASS expresses an opaque DEPTH-TESTED draw as two raster
 * passes of ONE kernel over the same triangle grid.  Apple9 has no shared
 * memory or barriers, so the default single-pass kernel arbitrates depth with
 * atomicMin while writing colour unordered: a farther triangle can overwrite a
 * nearer triangle's colour (frame-varying corruption on the teapot).  The
 * kernel gains `uniform int uPass`; the backend patches it per dispatch:
 *   uPass 0 (depth prepass): computes the 24-bit depth, packs it with an 8-bit
 *     triangle tie-break into one word and atomicMin's it into the depth
 *     buffer; never runs the FS or touches the framebuffer.
 *   uPass 1 (colour pass): runs only fragments whose packed word equals the
 *     depth buffer word (the unique winner of each pixel), then shades, blends
 *     and writes the framebuffer without touching depth.
 * layout.geom_tpw is 256 (one-lane-per-triangle, 16x16 local) regardless of
 * the FS.  The daemon needs geom_kind 6 (two raster jobs, uPass patched). */
#define SPIRV_GEOM_ORDERED_PASS     0x4u

/* SPIRV_GEOM_PIXEL_ORDERED is the Apple9 sibling of SPIRV_GEOM_PIXEL_OWNED for
 * draws whose pixel result depends on triangle order (blending, or no depth
 * test).  local_size 16x16, ONE LANE PER PIXEL, launched over the pixel grid of
 * the target.  Apple9 rejects shared memory and barriers, so instead of the
 * shared-memory candidate bin each pixel walks uTriCount in submission order,
 * resolving every triangle that covers it into local colour/depth words and
 * writing the framebuffer once.  layout.geom_tpw is 0 and the daemon needs
 * geom_kind 7 to launch the pixel grid. */
#define SPIRV_GEOM_PIXEL_ORDERED    0x8u

int spirv_to_geom_kernels_ex(spirv_module *vmod, const spirv_entry *vs,
                             spirv_module *fmod, const spirv_entry *fs,
                             uint32_t flags,
                             spirv_geom_kernels *out, char *err, size_t errsz);

/* ---- fullscreen (pixel-parallel compute, geom_kind 0) route ----------------
 * The portablegl twin of a shadertoy-style full-screen pass: when a fragment
 * entry's output depends on NOTHING but gl_FragCoord.xy plus its uniforms and
 * sampled textures, the whole effect collapses to one compute kernel with one
 * invocation per framebuffer pixel, and the daemon dispatches it over the
 * framebuffer instead of running a per-triangle rasterizer.  That is the route
 * the OpenGL tuner takes on Adreno, and the reason it beats the Vulkan two-pass
 * rasterizer by 4-5x on the same shader.
 *
 * spirv_fullscreen_gate() answers the STRUCTURAL half of that question without
 * emitting anything: 0 = eligible, -1 = not eligible with a short reason in err.
 * It requires a fragment entry that
 *   - writes exactly one vec4 colour output,
 *   - declares NO input varyings and does NOT read gl_FrontFacing,
 *   - reads gl_FragCoord, and reads ONLY its .x / .y components: every use of
 *     the loaded FragCoord value must be an OpCompositeExtract / OpVectorShuffle
 *     limited to components 0..1 (or an OpCopyObject chain), because the kernel
 *     has no per-triangle z / 1/w to supply for .z / .w,
 *   - contains no OpKill (a discarded pixel would keep the canvas contents,
 *     which the daemon's first-frame path does not seed from the attachment).
 * Everything else (samplers, flattened UBO / push members) is reported through
 * the layout exactly like the geom route.
 *
 * That is necessary but NOT sufficient: the draw must also rasterise the whole
 * render target (verified by the back-end against the real vertex data) and use
 * no depth test, no blend and no culling.  The back-end owns those checks.
 *
 * spirv_to_fullscreen_kernel() generates the kernel source.  It re-runs the gate
 * first, so a caller may simply try it and fall back on -1.  On success *out_src
 * is a malloc()ed GLSL ES 3.10 source the caller frees, and *Lout carries the
 * sampler list + flattened members with fs_route set.  The kernel declares
 * exactly ONE SSBO (binding 0, the framebuffer), local_size 32x8x1, and the
 * uniforms uViewportWH / uFbStride / uFbSwizzle. */
int spirv_fullscreen_gate(spirv_module *fmod, const spirv_entry *fs,
                          char *err, size_t errsz);

int spirv_to_fullscreen_kernel(spirv_module *fmod, const spirv_entry *fs,
                               spirv_geom_layout *Lout, char **out_src,
                               char *err, size_t errsz);

#ifdef __cplusplus
}
#endif

#endif /* VULKAN_SPIRV_TO_GLSL_H */
