/*
 * kudacc-nv - kudacc backend executable: kmeta sidecar -> sm_87 cubin.
 *
 * Compiles each kernel's embedded GLSL ES 3.20 compute shader through the
 * shared pglcompiler frontend + the GA10B nvcompiler backend, then packs all
 * kernels into one multi-kernel cubin (nv_cubin_build_multi) that the ga10b
 * module loader + libkuda consume unchanged.
 *
 * Parameter placement mirrors what the SASS reads (nv_meta.h cb0 layout):
 *   scalar arg  -> cb0[NV_UNIFORM_BASE_OFF + dword*4]  (uniform reflection)
 *   pointer arg -> cb0[pointer_base + linked*8]        (SSBO base VA)
 * The frontend renumbers blocks. Keep linked indices even when moving the
 * pointer table next to the scalars. KPARAM_INFO is relative to param_base.
 *
 * gridDim: codegen emits u_gdimx/y/z uniforms (the Adreno backend needs them);
 * here they are rewritten to load_num_workgroups, which the backend reads
 * from the QMD grid fields at c[0][0x0c] - no runtime uniform wiring needed.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#include "kmeta.h"
#include "kcaps.h"
#include "kmeta_contract.h"
#include "pglcompiler_frontend.h"
#include "nv_backend.h"
#include "nv_cubin.h"
#include "nv_meta.h"
#include "nv_sass.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_range_analysis.h"

#define GLOBAL_BASE_OFF 0x118u

static void die(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "kudacc-nv: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

static void relocate_ssbos(struct nv_be_result *be, uint32_t base, uint32_t count,
                           const char *name)
{
    for (uint32_t i = 0; i < be->bin_words; i += 4) {
        uint32_t *w = be->bin + i;
        unsigned op = nv_get_field(w, 0, 12);
        if ((op != 0x625 && op != 0xa02) || nv_get_field(w, 54, 59)) continue;
        unsigned off = nv_get_field(w, 38, 54);
        if (off < NV_SSBO_BASE_OFF) continue;
        unsigned slot = off - NV_SSBO_BASE_OFF;
        if (slot >= count * 8u || slot % (op == 0x625 ? 8u : 4u))
            die("%s: invalid SSBO reference at cb0[%#x]", name, off);
        nv_set_field(w, 38, 54, base + slot);
    }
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

/* uniform reflection lookup: dense byte offset of a named scalar uniform,
 * or UINT32_MAX when the kernel never reads it */
static uint32_t unif_byte(const struct pglc_stage *st, const char *name)
{
    for (uint32_t i = 0; i < st->num_uniform_bindings; i++)
        if (!strcmp(st->uniform_bindings[i].name, name))
            return st->uniform_bindings[i].dword_offset * 4u;
    return UINT32_MAX;
}

/* linked SSBO index carrying a declared binding, or -1 */
static int linked_index(const struct pglc_fe_shaders *sh, uint32_t binding)
{
    uint32_t n = pglc_fe_num_ssbos(sh);
    for (uint32_t i = 0; i < n; i++)
        if (pglc_fe_ssbo_binding(sh, i) == binding)
            return (int)i;
    return -1;
}

static void lower_null_mask(nir_shader *nir, uint32_t byte, const uint32_t *slots,
                            uint32_t count, const char *name)
{
    if (byte == UINT32_MAX) return;
    /* The daemon binds every unused slot and every NULL argument to the same private scratch VA. */
    for (uint32_t i = 0; i < count; i++)
        if (slots[i] == NV_MAX_SSBO - 1)
            die("%s: pointer tests need one free SSBO slot for the null binding", name);
    nir_foreach_function_impl(impl, nir) {
        nir_builder b = nir_builder_create(impl);
        nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_intrinsic) continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_load_uniform ||
                    nir_intrinsic_base(intr) != byte) continue;
                if (intr->def.num_components != 1 || !nir_src_is_const(intr->src[0]) ||
                    nir_src_as_uint(intr->src[0]) != 0)
                    die("%s: unexpected null mask load", name);
                b.cursor = nir_before_instr(instr);
                uint32_t used = nir_def_bits_used(nir_get_scalar(&intr->def, 0));
                nir_def *zero = nir_imm_int(&b, 0);
                nir_def *scratch = nir_load_ssbo_address(&b, 2, 32,
                    nir_imm_int(&b, NV_MAX_SSBO - 1), zero);
                nir_def *mask = zero;
                for (uint32_t i = 0; i < count; i++) {
                    if (!(used & (1u << i))) continue;
                    nir_def *addr = nir_load_ssbo_address(&b, 2, 32,
                        nir_imm_int(&b, slots[i]), zero);
                    nir_def *diff = nir_ixor(&b, addr, scratch);
                    nir_def *bits = nir_ior(&b, nir_channel(&b, diff, 0), nir_channel(&b, diff, 1));
                    nir_def *bit = nir_bcsel(&b, nir_ieq_imm(&b, bits, 0), nir_imm_int(&b, 1u << i), zero);
                    mask = nir_ior(&b, mask, bit);
                }
                nir_def_replace(&intr->def, mask);
            }
        }
    }
}

/* Rewrite u_gdim{xyz} uniform loads to load_num_workgroups components (the
 * QMD grid fields).  Runs on the linked NIR before the backend clones it. */
static void lower_grid_dim(nir_shader *nir, const uint32_t byte[3])
{
    nir_foreach_function_impl(impl, nir) {
        nir_builder b = nir_builder_create(impl);
        nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_intrinsic)
                    continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_load_uniform ||
                    intr->def.num_components != 1)
                    continue;
                uint32_t off = nir_intrinsic_base(intr);
                for (int i = 0; i < 3; i++) {
                    if (byte[i] == UINT32_MAX || off != byte[i])
                        continue;
                    b.cursor = nir_before_instr(instr);
                    nir_def *grid = nir_load_num_workgroups(&b);
                    nir_def *comp = nir_channel(&b, grid, i);
                    nir_def_rewrite_uses(&intr->def, comp);
                    nir_instr_remove(instr);
                    break;
                }
            }
        }
    }
}

/* Rewrite u_bdim{xyz} uniform loads to load_workgroup_size components (the
 * QMD CTA thread dimensions in cb0[0x00]).  The backend's
 * nir_lower_compute_system_values() folds load_workgroup_size to a constant
 * unless info.workgroup_size_variable is set, so mark it here. */
static void lower_block_dim(nir_shader *nir, const uint32_t byte[3])
{
    nir->info.workgroup_size_variable = true;
    nir_foreach_function_impl(impl, nir) {
        nir_builder b = nir_builder_create(impl);
        nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_intrinsic)
                    continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_load_uniform ||
                    intr->def.num_components != 1)
                    continue;
                uint32_t off = nir_intrinsic_base(intr);
                for (int i = 0; i < 3; i++) {
                    if (byte[i] == UINT32_MAX || off != byte[i])
                        continue;
                    b.cursor = nir_before_instr(instr);
                    nir_def *bdim = nir_load_workgroup_size(&b);
                    nir_def *comp = nir_channel(&b, bdim, i);
                    nir_def_rewrite_uses(&intr->def, comp);
                    nir_instr_remove(instr);
                    break;
                }
            }
        }
    }
}

/* The single capability declaration for this target.  Status is per
 * dimension: a hardware bit or an in-tree encoder is not "implemented", and
 * nothing here claims a feature the pipeline does not carry end to end. */
static void emit_caps(int sm)
{
    struct kcaps c;
    memset(&c, 0, sizeof c);
    c.target = sm >= 100 ? "dgx.spark" : "orin.nano";
    c.arch = sm >= 100 ? "sm_121a" : "sm_87";
    c.backend = "kudacc-nv";
    c.container = "cubin";
    c.glsl_profile = "320 es";
    const struct nv_hw_profile *hw = sm >= 100 ? nv_hw_gb10() : nv_hw_ga10b();
    c.hardware_profile = hw->name;
    c.hardware_profile_version = hw->version;
    c.pointer_bytes = 8;
    c.param_base = KMETA_PARAM_BASE;
    c.max_params = KMETA_MAX_PARAMS;
    c.max_ssbo = NV_MAX_SSBO;
    c.cb0_bytes = sm >= 100 ? 0x3a8u : NV_CB0_SIZE;
    c.shared_bytes = hw->resources.static_shared_bytes;
    c.warp_lanes = hw->resources.warp_lanes;
    c.subgroup_lanes = hw->resources.warp_lanes;

    /* int64/fp16: SASS has the instructions, but no lowering path is wired
     * through codegen -> NIR -> backend, so compiler/runtime/tested stay 0. */
    c.feat[KCAP_INT64].hw = 1;
    c.feat[KCAP_FP16].hw = 1;
    /* fp64 arithmetic and conversions are implemented, run and board-verified
     * (route_topk bit-exact against nvcc; accprobe's double probes exact).
     * FP64 is variable-latency and carries the MIO write scoreboard.  Double
     * division is lowered too (RCP64 + DFMA refinement) and is exact on the
     * isolation probe, but idx_scores still shows a bounded 6-ULP residual
     * against nvcc that lives in the float sqrtf path, so it stays declared
     * divergent rather than bit-exact. */
    c.feat[KCAP_FP64].hw = 1;
    c.feat[KCAP_FP64].compiler = 1;
    c.feat[KCAP_FP64].runtime = 1;
    c.feat[KCAP_FP64].tested = 1;
    /* Integer SSBO atomicAdd emits (ATOMG), runs on GA10B and is bit-exact
     * against nvcc in the board parity suite (atomic_hist).  Float atomics
     * are still declined with attribution, so this declares the integer
     * path only. */
    c.feat[KCAP_ATOMICS].hw = 1;
    c.feat[KCAP_ATOMICS].compiler = 1;
    c.feat[KCAP_ATOMICS].runtime = 1;
    c.feat[KCAP_ATOMICS].tested = 1;
    /* shuffle: emitted as subgroupShuffle, but the CUDA mask/width are
     * dropped, so the semantics are not preserved end to end. */
    /* Divergent-flow shuffle lowering is a configuration decision, not a
     * fixed target property: declare what this build actually does. */
    c.feat[KCAP_DIV_SHFL].hw = 1;
    {
        const char *e = getenv("KUDACC_DIV_SHFL");
        c.feat[KCAP_DIV_SHFL].compiler = (e && e[0] == '1') ? 1 : 0;
    }
    c.feat[KCAP_WARP_SHUFFLE].hw = 1;
    c.feat[KCAP_WARP_SHUFFLE].compiler = 1;
    c.feat[KCAP_WARP_SHUFFLE].runtime = 1;
    /* WMMA/ldmatrix/cp.async: mma.h is a stub, so the C++ API is not
     * implemented even though the hardware has the instructions. */
    c.feat[KCAP_WMMA].hw = 1;
    /* Inline PTX is accepted for a whitelisted subset, not generally: kfe
     * parses asm volatile only for mma.sync m16n8k64 u4/s4 and m16n8k32
     * u8/s8 and s8/s8, lowers them to IMMA, and rejects every other template
     * with an explicit error.  That subset is what the quantized GEMV path
     * runs on, and it is bit-exact against nvcc on GA10B. */
    c.feat[KCAP_INLINE_PTX].hw = 1;
    c.feat[KCAP_INLINE_PTX].compiler = 1;
    c.feat[KCAP_INLINE_PTX].runtime = 1;
    c.feat[KCAP_INLINE_PTX].tested = 1;
    /* __threadfence(): MEMBAR at device scope, encoding verified bit-exact
     * against nvcc sm_87 (opcode 0x992, scope 2).  The fence_probe parity case
     * orders a global store before a peer-thread read and is bit-exact against
     * both nvcc and the host reference on GA10B. */
    c.feat[KCAP_THREADFENCE].hw = 1;
    c.feat[KCAP_THREADFENCE].compiler = 1;
    c.feat[KCAP_THREADFENCE].runtime = 1;
    c.feat[KCAP_THREADFENCE].tested = 1;
    kcaps_emit_json(&c, stdout);
}

static void emit_hardware_profile(int sm)
{
    const struct nv_hw_profile *p = sm >= 100 ? nv_hw_gb10() : nv_hw_ga10b();
    printf("{\"name\":\"%s\",\"version\":%u,\"arch\":\"sm_%u\",",
           p->name, p->version, p->sm);
#define FIELD(group, field) printf("\"" #field "\":%u,", p->group.field)
    printf("\"resources\":{");
    FIELD(resources, warp_lanes);
    FIELD(resources, static_shared_bytes);
    FIELD(resources, allocatable_gprs);
    FIELD(resources, reserved_gprs);
    FIELD(resources, declared_gpr_granule);
    FIELD(resources, min_declared_gprs);
    FIELD(resources, registers_per_sm);
    FIELD(resources, registers_per_block);
    FIELD(resources, registers_per_warp_unit);
    FIELD(resources, sm_subpartitions);
    FIELD(resources, max_threads_per_block);
    printf("\"max_warps_per_sm\":%u},", p->resources.max_warps_per_sm);
    printf("\"timing\":{");
    FIELD(timing, alu_cycles);
    FIELD(timing, predicate_cycles);
    FIELD(timing, conversion_cycles);
    FIELD(timing, wide_high_cycles);
    FIELD(timing, imma_cycles);
    FIELD(timing, issue_cycles);
    FIELD(timing, lsu_address_slots);
    FIELD(timing, predicate_guard_slots);
    FIELD(timing, shuffle_issue_cycles);
    FIELD(timing, store_issue_cycles);
    printf("\"branch_issue_cycles\":%u},", p->timing.branch_issue_cycles);
    printf("\"policy\":{");
    FIELD(policy, run_slots);
    FIELD(policy, load_shadow_slots);
    FIELD(policy, shared_load_shadow_slots);
    FIELD(policy, dependency_penalty);
    FIELD(policy, load_priority);
    FIELD(policy, weight_priority);
    FIELD(policy, address_pairs);
    FIELD(policy, compact_address_pairs);
    FIELD(policy, mixed_address_pairs);
    FIELD(policy, imma_load_pairs);
    FIELD(policy, compact_imma_load_pairs);
    FIELD(policy, max_unroll_iterations);
    printf("\"max_unroll_iterations_aggressive\":%u}}\n", p->policy.max_unroll_iterations_aggressive);
#undef FIELD
}

int main(int argc, char **argv)
{
    const char *inpath = NULL, *outpath = NULL, *reportpath = NULL;
    int sm = 87, query_caps = 0, query_profile = 0;
    struct kcap_list report;
    memset(&report, 0, sizeof report);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--arch") && i + 1 < argc) {
            const char *a = argv[++i];
            if (!strcmp(a, "sm_87") || !strcmp(a, "87")) sm = 87;
            else if (!strcmp(a, "sm_121a") || !strcmp(a, "sm_121") ||
                     !strcmp(a, "121") || !strcmp(a, "121a")) sm = 121;
            else die("unsupported --arch '%s' (sm_87 | sm_121a)", a);
        }
        else if (!strcmp(argv[i], "--caps")) query_caps = 1;
        else if (!strcmp(argv[i], "--hardware-profile")) query_profile = 1;
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) outpath = argv[++i];
        else if (!strcmp(argv[i], "--report") && i + 1 < argc)
            reportpath = argv[++i];
        else if (!inpath) inpath = argv[i];
        else die("unexpected argument %s", argv[i]);
    }
    if (query_caps) { emit_caps(sm); return 0; }
    if (query_profile) { emit_hardware_profile(sm); return 0; }
    if (!inpath || !outpath)
        die("usage: kudacc-nv <sidecar.kmeta> -o <out.cubin> "
            "[--report <file>] [--caps]");

    nv_be_set_arch(sm);
    nv_cubin_set_target(sm);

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

    struct nv_cubin_kernel *ks =
        (struct nv_cubin_kernel *)calloc(h.kernel_count, sizeof(*ks));
    struct nv_cubin_param *params =
        (struct nv_cubin_param *)calloc((size_t)h.kernel_count * KMETA_MAX_PARAMS,
                                       sizeof(*params));
    if (!ks || !params) die("out of memory");
    uint8_t cb0[0x400];
    memset(cb0, 0, sizeof(cb0));

    for (uint32_t ki = 0; ki < h.kernel_count; ki++) {
        const struct kmeta_kernel *rp = (const struct kmeta_kernel *)
            (sc + sizeof h + (size_t)ki * sizeof(struct kmeta_kernel));
        struct kmeta_kernel r;
        memcpy(&r, rp, sizeof r);
        char *src = (char *)malloc((size_t)r.glsl_bytes + 1);
        if (!src) die("out of memory");
        memcpy(src, payload + r.glsl_offset, r.glsl_bytes);
        src[r.glsl_bytes] = 0;

        char log[4096] = {0};
        struct pglc_fe_shaders *sh = NULL;
        /* NV profile: GLSL ES 3.20 (desktop 450 is blocked by the vendored
         * frontend's undefined HAVE_OPENGL).  SSBO limits are set explicitly
         * so a future desktop profile cannot silently fall back to 4/4096. */
        if (!pglc_fe_compile_compute_profile(src, nv_be_nir_options(),
                                             320, true, NV_MAX_SSBO,
                                             1u << 27, &sh, log, sizeof(log)))
            die("%s: frontend: %s", r.name, log);
        nir_shader *cs = pglc_fe_nir(sh, PGLC_STAGE_COMPUTE);
        if (!cs) die("%s: no compute NIR", r.name);

        struct pglc_stage st;
        memset(&st, 0, sizeof(st));
        pglc_fe_build_uniform_bindings(cs, &st);

        uint32_t gdim[3] = { UINT32_MAX, UINT32_MAX, UINT32_MAX };
        if (r.grid_dim_present) {
            gdim[0] = unif_byte(&st, "u_gdimx");
            gdim[1] = unif_byte(&st, "u_gdimy");
            gdim[2] = unif_byte(&st, "u_gdimz");
            lower_grid_dim(cs, gdim);
        }
        uint32_t bdim[3] = { UINT32_MAX, UINT32_MAX, UINT32_MAX };
        if (r.block_dim_present) {
            bdim[0] = unif_byte(&st, "u_bdimx");
            bdim[1] = unif_byte(&st, "u_bdimy");
            bdim[2] = unif_byte(&st, "u_bdimz");
            lower_block_dim(cs, bdim);
        }

        uint32_t slots[NV_MAX_SSBO];
        uint32_t spare_ssbo = pglc_fe_num_ssbos(sh);
        for (uint32_t i = 0; i < r.pointer_count; i++) {
            int li = linked_index(sh, i);
            if (li < 0) {
                if (spare_ssbo >= NV_MAX_SSBO)
                    die("%s: no spare SSBO slot for unused arg %u", r.name, r.pointer_ordinals[i]);
                li = (int)spare_ssbo++;
            }
            slots[i] = (uint32_t)li;
        }
        if (r.null_mask_present)
            lower_null_mask(cs, unif_byte(&st, "u_null_mask"), slots, r.pointer_count, r.name);

        struct nv_be_result be;
        memset(&be, 0, sizeof(be));
        if (!nv_be_compile_compute(cs, &be, NV_MAX_SSBO, log, sizeof(log)))
            die("%s: backend: %s", r.name, log);
        if (be.skipped) {
            /* The only skip this backend produces is the static-shared gate.
             * Anything else is an unattributed loss and must fail the build
             * rather than silently shrink the container. */
            if (!strstr(log, "exceeds the 48KB"))
                die("%s: unattributed backend skip: %s", r.name, log);
            fprintf(stderr, "%s: decline shared_cap: %s\n", r.name, log);
            kcap_list_add(&report, r.name, KCAP_DECLINE, KCAP_SHARED_CAP, log);
            continue;
        }

        /* Reserve slots for stripped arguments before choosing the pointer base. */
        struct nv_cubin_param *kp = params + (size_t)ki * KMETA_MAX_PARAMS;
        uint32_t end = 0, spare = 0;
        for (uint32_t i = 0; i < st.num_uniform_bindings; i++) {
            uint32_t e = (st.uniform_bindings[i].dword_offset +
                          st.uniform_bindings[i].num_components) * 4u;
            if (e > spare) spare = e;
        }
        for (uint32_t pi = 0; pi < r.nparams; pi++) {
            const struct kmeta_param *p = &r.params[pi];
            uint32_t off;
            if (p->kind == KMETA_ARG_POINTER) {
                off = NV_SSBO_BASE_OFF + slots[p->binding] * 8u;
            } else {
                char nm[24];
                snprintf(nm, sizeof nm, "p%u", p->ordinal);
                uint32_t b = unif_byte(&st, nm);
                if (b == UINT32_MAX) {
                    b = spare;
                    spare += (p->size + 3u) & ~3u;
                }
                off = NV_UNIFORM_BASE_OFF + b;
                if (off + p->size > NV_SSBO_BASE_OFF)
                    die("%s: uniform space exhausted at arg %u",
                        r.name, p->ordinal);
            }
            kp[pi].ordinal = p->ordinal;
            kp[pi].offset = (uint16_t)off;
            kp[pi].size = p->size;
            if (off + p->size > end) end = off + p->size;
        }

        uint32_t origin = 0, bank_size = be.tex_mask ? NV_CB0_SIZE : NV_TEXDESC_OFF;
        /* Blackwell's fixed launch window (descriptor 0x358, blockDim 0x360,
         * gridDim 0x370, stack 0x37c) lives above the legacy 0x280 cb0 size;
         * the daemon sizes QMD CB0 from this section, so cover the whole
         * fixed head (nvcc emits 0x3a8 for a param-less/4-param kernel). */
        if (sm >= 100)
            bank_size = 0x3a8u;
        uint32_t pointers = (NV_UNIFORM_BASE_OFF + spare + 7u) & ~7u;
        uint32_t limit = pointers + 8u * spare_ssbo;
        /* A zero base makes the daemon scan all fixed SSBO slots for null bindings. */
        if (sm < 100 && !r.null_mask_present && !be.tex_mask && r.pointer_count &&
            spare_ssbo == r.pointer_count && limit <= GLOBAL_BASE_OFF) {
            origin = NV_UNIFORM_BASE_OFF;
            end = limit;
            bank_size = GLOBAL_BASE_OFF + 8u;
            for (uint32_t pi = 0; pi < r.nparams; pi++) {
                uint32_t off = kp[pi].offset;
                if (r.params[pi].kind == KMETA_ARG_POINTER)
                    off = pointers + (off - NV_SSBO_BASE_OFF);
                kp[pi].offset = (uint16_t)(off - origin);
            }
            relocate_ssbos(&be, pointers, spare_ssbo, r.name);
        }

        ks[ki].name = rp->name;   /* sidecar buffer lives until exit */
        ks[ki].sass = be.bin;
        ks[ki].sass_words = be.bin_words;
        ks[ki].meta = be.meta;
        ks[ki].meta.param_base = origin;
        ks[ki].meta.param_bytes = (end - origin + 3u) & ~3u;
        ks[ki].params = kp;
        ks[ki].nparams = r.nparams;
        ks[ki].cbank0 = cb0;
        ks[ki].cbank0_size = bank_size;

        free(st.uniform_bindings);
        pglc_fe_shaders_free(sh);
        free(src);
        kcap_list_add(&report, r.name, KCAP_EMIT, -1, NULL);
        /* be.bin ownership moves into ks[ki]; free the rest of be */
        be.bin = NULL;
        nv_be_result_free(&be);
    }

    /* skipped kernels leave holes: compact before sizing the image */
    uint32_t ko = 0, i;
    for (i = 0; i < h.kernel_count; i++)
        if (ks[i].sass != NULL) ks[ko++] = ks[i];
    uint32_t cap = nv_cubin_build_multi(ks, ko, NULL, 0);
    if (!cap) die("cubin size query failed");
    uint8_t *out = (uint8_t *)malloc(cap);
    if (!out) die("out of memory");
    uint32_t n = nv_cubin_build_multi(ks, ko, out, cap);
    if (!n) die("cubin build failed");
    FILE *f = fopen(outpath, "wb");
    if (!f) die("cannot create %s", outpath);
    if (fwrite(out, 1, n, f) != n) die("short write %s", outpath);
    fclose(f);

    for (uint32_t ki = 0; ki < ko; ki++)
        free((void *)ks[ki].sass);
    if (reportpath && kcap_report_write(&report, reportpath))
        die("cannot write report %s", reportpath);
    kcap_list_free(&report);
    free(ks);
    free(params);
    free(out);
    free(sc);
    return 0;
}