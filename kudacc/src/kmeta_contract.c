/*
 * kmeta_contract.c - rule-enumerated checker for the kmeta semantic contract.
 *
 * Every rule C01..C15 is a total, bounded predicate over the sidecar blob
 * (records + embedded GLSL text).  The checker is the machine-checked
 * antecedent of the preservation argument in docs/wiki/31-kudacc.md §31.10:
 * the producer (codegen) and every GPU backend run it fail-closed, and
 * tests/test_contract.c proves each rule live by a targeted counterexample.
 *
 * Written to compile as both C99 (codegen/driver/tests) and C++17 (the
 * backend executables are linked with the host C++ driver).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#include "kmeta_contract.h"

/* ---- the rule enumeration (single source of truth) ----------------------- */

const struct kmeta_contract_rule kmeta_contract_rules[] = {
{ "C01", "header well-formedness",
  "magic == KMETA_MAGIC, version == KMETA_VERSION, header_bytes == "
  "sizeof(kmeta_header), kernel_count >= 1, total_bytes == blob size, and "
  "the blob holds header + kernel_count records.",
  "artifact identity: every consumer parses the same framing" },
{ "C02", "GLSL payload framing",
  "per record: glsl_bytes > 0, glsl_offset is the running 4-byte-aligned "
  "stride of (previous glsl_bytes + NUL), offset+bytes+NUL inside the "
  "payload, payload ends exactly at the last stride, and the text starts "
  "with a supported GLSL ES version header ('#version 310 es' or "
  "'#version 320 es').",
  "the backend compiles exactly the shader the frontend emitted" },
{ "C03", "kernel identity",
  "name is NUL-terminated within KMETA_NAME_MAX, non-empty, and unique "
  "across records.",
  "module_get_function(name) resolves to one lowered kernel" },
{ "C04", "parameter window ABI",
  "nparams <= KMETA_MAX_PARAMS, nparams == pointer_count + scalar_count "
  "(counts match the actual kinds), ordinal == declaration index, kind is "
  "pointer/scalar, size is 8 for pointers and 4 for scalars, and offset == "
  "align-to-size of the previous argument end (dense, no overlap).",
  "argument correspondence: launch arg i lands where the kernel reads arg i" },
{ "C05", "SSBO binding order",
  "pointer_count <= KMETA_MAX_SSBO; pointer params carry dense bindings "
  "0..pointer_count-1 in ordinal order; pointer_ordinals[b] is the inverse "
  "map; scalar params carry binding 0xffff.",
  "buffer correspondence: launcher binding b is the b-th pointer argument" },
{ "C06", "element encoding",
  "elem_base is a defined KMETA_ELEM_*; pointer elem_size in "
  "{1,2,4,8,12,16} and 16 for FLOAT4; scalar elem_size == 0 with elem_base "
  "in {FLOAT,INT,UINT}.",
  "the backend picks the SSBO element type the pointee arithmetic expects" },
{ "C07", "flag hygiene",
  "flags only use KMETA_PARAM_ROWS|KMETA_PARAM_READONLY; READONLY implies "
  "a pointer param; ROWS implies rows_per_group != 0; grid_dim_present / "
  "block_dim_present / null_mask_present / uses_shuffle are 0 or 1; "
  "grid_stride is 0 or 1.",
  "launch-shaping and rewrite decisions read defined values only" },
{ "C08", "workgroup shape limits",
  "each local_size component >= 1 and the product <= 1024 (the CUDA "
  "per-block thread ceiling).",
  "the baked shape is a legal CUDA block shape" },
{ "C09", "baked shape agreement",
  "the GLSL layout(local_size_x/y/z) declaration equals record local_size.",
  "thread-index space: (blockIdx,threadIdx) <-> (WorkGroupID,LocalInvocationID)" },
{ "C10", "SSBO view agreement",
  "for each binding b the text declares exactly 'layout(std430, binding = b) "
  "[readonly ]buffer Buf<b> { <elem> b<b>[]; };' with <elem> the "
  "ssbo_elem_name of the param's elem_base and readonly iff "
  "KMETA_PARAM_READONLY; the number of Buf declarations == pointer_count.",
  "memory view: byte-offset SSBO accesses address the argument's buffer" },
{ "C11", "scalar uniform agreement",
  "each scalar ordinal i has 'uniform <t> p<i>;' with <t> matching elem_base "
  "(float/int/uint, bool allowed for UINT); the total uniform declaration "
  "count == scalar_count + 7 (the six gdim/bdim components + u_null_mask).",
  "scalar value correspondence incl. the 64->32-bit narrowing domain" },
{ "C12", "builtin-use flag agreement",
  "grid_dim_present iff the text reads uvec3(u_gdimx, u_gdimy, u_gdimz); "
  "block_dim_present iff it reads uvec3(u_bdimx, u_bdimy, u_bdimz); "
  "null_mask_present iff it tests u_null_mask.",
  "gridDim/blockDim/null runtime values: backends rewrite exactly what is read" },
{ "C13", "null-mask bit domain",
  "every 'u_null_mask & 0x..' constant is non-zero and fits in "
  "pointer_count bits.",
  "pointer truth tests observe the launcher-set null bits, not garbage" },
{ "C14", "shared budget agreement",
  "the byte sum of all 'shared <type> name[len];' declarations (primitive "
  "GLSL type sizes) equals record shared_size; unknown shared types fail.",
  "shared allocation suffices for every __shared__ object" },
{ "C15", "shuffle agreement",
  "uses_shuffle iff the text calls subgroupShuffle*; when set, the "
  "GL_KHR_shader_subgroup_shuffle extension is required.",
  "warp shuffle lowers to subgroup shuffle under the lane-map obligation" },
};

const unsigned kmeta_contract_rule_count =
    (unsigned)(sizeof kmeta_contract_rules / sizeof kmeta_contract_rules[0]);

/* ---- report plumbing ------------------------------------------------------ */

static void viol(struct kmeta_contract_report *rep, const char *rule,
                 const char *kernel, const char *fmt, ...)
{
    va_list ap;
    if (!rep) return;
    rep->nviolations++;
    if (rep->nstored >= KMETA_CONTRACT_MAX_VIOLATIONS) return;
    {
        struct kmeta_violation *v = &rep->v[rep->nstored++];
        snprintf(v->rule, sizeof v->rule, "%s", rule);
        snprintf(v->kernel, sizeof v->kernel, "%s", kernel ? kernel : "");
        va_start(ap, fmt);
        vsnprintf(v->detail, sizeof v->detail, fmt, ap);
        va_end(ap);
    }
}

void kmeta_contract_format(const struct kmeta_contract_report *rep,
                           char *buf, size_t bufsz)
{
    if (!buf || !bufsz) return;
    buf[0] = 0;
    if (!rep || rep->nviolations == 0) {
        snprintf(buf, bufsz, "no violations");
        return;
    }
    {
        const struct kmeta_violation *v = &rep->v[0];
        if (v->kernel[0])
            snprintf(buf, bufsz, "%s %s: %s", v->rule, v->kernel, v->detail);
        else
            snprintf(buf, bufsz, "%s: %s", v->rule, v->detail);
    }
}

/* ---- bounded text helpers -------------------------------------------------- */

static unsigned count_occurs(const char *text, const char *needle)
{
    unsigned n = 0;
    size_t nl = strlen(needle);
    const char *p = text;
    while ((p = strstr(p, needle)) != NULL) { n++; p += nl; }
    return n;
}

/* lines beginning with `prefix` (text start or just after '\n') */
static unsigned count_lines(const char *text, const char *prefix)
{
    unsigned n = 0;
    size_t pl = strlen(prefix);
    const char *p = text;
    for (;;) {
        if (!strncmp(p, prefix, pl)) n++;
        p = strchr(p, '\n');
        if (!p) break;
        p++;
    }
    return n;
}

/* GLSL SSBO element declaration name (mirrors codegen ssbo_elem_name) */
static const char *elem_decl_name(unsigned kind)
{
    switch (kind) {
    case KMETA_ELEM_FLOAT: case KMETA_ELEM_FLOAT4: return "float";
    case KMETA_ELEM_INT:   return "int";
    default:               return "uint";
    }
}

/* byte size of a primitive GLSL shared-array element; -1 when unknown */
static int shared_type_bytes(const char *t)
{
    if (!strcmp(t, "float") || !strcmp(t, "int") || !strcmp(t, "uint"))
        return 4;
    if (!strcmp(t, "bool")) return 1;
    if (!strncmp(t, "vec", 3) || !strncmp(t, "ivec", 4) ||
        !strncmp(t, "uvec", 4)) {
        const char *d = t + strlen(t) - 1;
        if (*d >= '2' && *d <= '4' && !d[1]) return 4 * (*d - '0');
    }
    return -1;
}

/* ---- record-level rules (C03..C08) ----------------------------------------- */

static void check_identity(struct kmeta_contract_report *rep,
                           const struct kmeta_kernel *r, unsigned ki,
                           const uint8_t *recs, unsigned nk)
{
    char name[KMETA_NAME_MAX + 1];
    unsigned j;
    memcpy(name, r->name, KMETA_NAME_MAX);
    name[KMETA_NAME_MAX] = 0;
    if (!memchr(r->name, 0, KMETA_NAME_MAX)) {
        viol(rep, "C03", name, "name not NUL-terminated");
        return;
    }
    if (!name[0]) { viol(rep, "C03", "", "record %u: empty name", ki); return; }
    for (j = 0; j < ki; j++) {
        const struct kmeta_kernel *p = (const struct kmeta_kernel *)
            (recs + (size_t)j * sizeof *p);
        if (!strncmp(p->name, name, KMETA_NAME_MAX)) {
            viol(rep, "C03", name, "duplicate kernel name (record %u)", j);
            return;
        }
    }
}

static void check_params(struct kmeta_contract_report *rep,
                         const struct kmeta_kernel *r, const char *name)
{
    unsigned i, nptr = 0, nscal = 0, bind = 0;
    uint32_t prev_end = 0;

    /* C04: window ABI */
    if (r->nparams > KMETA_MAX_PARAMS)
        viol(rep, "C04", name, "nparams %u > %u", r->nparams, KMETA_MAX_PARAMS);
    for (i = 0; i < r->nparams && i < KMETA_MAX_PARAMS; i++) {
        const struct kmeta_param *p = &r->params[i];
        uint32_t size = (p->kind == KMETA_ARG_POINTER) ? 8u : 4u;
        uint32_t off;
        if (p->ordinal != i)
            viol(rep, "C04", name, "param %u: ordinal %u != index", i, p->ordinal);
        if (p->kind != KMETA_ARG_POINTER && p->kind != KMETA_ARG_SCALAR) {
            viol(rep, "C04", name, "param %u: bad kind %u", i, p->kind);
            continue;
        }
        if (p->size != size)
            viol(rep, "C04", name, "param %u: size %u != %u", i, p->size, size);
        off = (prev_end + size - 1u) & ~(size - 1u);
        if (p->offset != off)
            viol(rep, "C04", name, "param %u: offset %u != aligned %u",
                 i, p->offset, off);
        prev_end = p->offset + size;
        if (p->kind == KMETA_ARG_POINTER) nptr++; else nscal++;
    }
    if (nptr != r->pointer_count || nscal != r->scalar_count)
        viol(rep, "C04", name, "counts: %u ptr + %u scalar != %u/%u declared",
             nptr, nscal, r->pointer_count, r->scalar_count);
    if (r->nparams != r->pointer_count + r->scalar_count)
        viol(rep, "C04", name, "nparams %u != pointer_count + scalar_count",
             r->nparams);

    /* C05: dense pointer-ordinal bindings + inverse map */
    if (r->pointer_count > KMETA_MAX_SSBO)
        viol(rep, "C05", name, "pointer_count %u > %u",
             r->pointer_count, KMETA_MAX_SSBO);
    for (i = 0; i < r->nparams && i < KMETA_MAX_PARAMS; i++) {
        const struct kmeta_param *p = &r->params[i];
        if (p->kind == KMETA_ARG_POINTER) {
            if (p->binding != bind)
                viol(rep, "C05", name, "param %u: binding %u != dense %u",
                     i, p->binding, bind);
            if (bind < KMETA_MAX_SSBO && r->pointer_ordinals[bind] != i)
                viol(rep, "C05", name, "pointer_ordinals[%u] = %u != %u",
                     bind, r->pointer_ordinals[bind], i);
            bind++;
        } else if (p->kind == KMETA_ARG_SCALAR && p->binding != 0xffff) {
            viol(rep, "C05", name, "scalar param %u: binding %u != 0xffff",
                 i, p->binding);
        }
    }

    /* C06: element encoding */
    for (i = 0; i < r->nparams && i < KMETA_MAX_PARAMS; i++) {
        const struct kmeta_param *p = &r->params[i];
        if (p->elem_base > KMETA_ELEM_FLOAT4) {
            viol(rep, "C06", name, "param %u: elem_base %u undefined",
                 i, p->elem_base);
            continue;
        }
        if (p->kind == KMETA_ARG_POINTER) {
            unsigned es = p->elem_size;
            if (es != 1 && es != 2 && es != 4 && es != 8 && es != 12 && es != 16)
                viol(rep, "C06", name, "param %u: elem_size %u invalid", i, es);
            if (p->elem_base == KMETA_ELEM_FLOAT4 && es != 16)
                viol(rep, "C06", name, "param %u: FLOAT4 pointee size %u != 16",
                     i, es);
        } else if (p->kind == KMETA_ARG_SCALAR) {
            if (p->elem_size != 0)
                viol(rep, "C06", name, "scalar param %u: elem_size %u != 0",
                     i, p->elem_size);
            if (p->elem_base > KMETA_ELEM_UINT)
                viol(rep, "C06", name, "scalar param %u: elem_base %u not scalar",
                     i, p->elem_base);
        }
    }

    /* C07: flag hygiene */
    for (i = 0; i < r->nparams && i < KMETA_MAX_PARAMS; i++) {
        const struct kmeta_param *p = &r->params[i];
        if (p->flags & ~(KMETA_PARAM_ROWS | KMETA_PARAM_READONLY))
            viol(rep, "C07", name, "param %u: unknown flag bits 0x%x",
                 i, p->flags & ~(KMETA_PARAM_ROWS | KMETA_PARAM_READONLY));
        if ((p->flags & KMETA_PARAM_READONLY) && p->kind != KMETA_ARG_POINTER)
            viol(rep, "C07", name, "param %u: READONLY on a scalar", i);
        if ((p->flags & KMETA_PARAM_ROWS) && r->rows_per_group == 0)
            viol(rep, "C07", name, "param %u: ROWS without rows_per_group", i);
    }
    if (r->grid_dim_present > 1 || r->block_dim_present > 1 ||
        r->null_mask_present > 1 || r->uses_shuffle > 1)
        viol(rep, "C07", name, "presence flags must be 0/1");
    if (r->grid_stride > 1)
        viol(rep, "C07", name, "grid_stride %u != 0/1", r->grid_stride);

    /* C08: workgroup shape limits */
    {
        uint64_t threads = 1;
        int d;
        for (d = 0; d < 3; d++) {
            if (r->local_size[d] == 0)
                viol(rep, "C08", name, "local_size[%d] == 0", d);
            threads *= r->local_size[d];
        }
        if (threads > 1024u)
            viol(rep, "C08", name, "workgroup %llu threads > 1024",
                 (unsigned long long)threads);
    }
}

/* ---- GLSL-text rules (C09..C15) --------------------------------------------- */

static void check_text(struct kmeta_contract_report *rep,
                       const struct kmeta_kernel *r, const char *name,
                       const char *text)
{
    unsigned i;

    /* C09: baked shape agreement */
    {
        const char *ls = strstr(text, "layout(local_size_x");
        unsigned x = 0, y = 0, z = 0;
        if (!ls || sscanf(ls, "layout(local_size_x = %u, local_size_y = %u, "
                          "local_size_z = %u)", &x, &y, &z) != 3)
            viol(rep, "C09", name, "no parseable local_size layout");
        else if (x != r->local_size[0] || y != r->local_size[1] ||
                 z != r->local_size[2])
            viol(rep, "C09", name, "GLSL local %ux%ux%u != meta %ux%ux%u",
                 x, y, z, r->local_size[0], r->local_size[1], r->local_size[2]);
    }

    /* C10: SSBO view agreement */
    for (i = 0; i < r->pointer_count && i < KMETA_MAX_SSBO; i++) {
        unsigned ord = r->pointer_ordinals[i];
        const struct kmeta_param *p;
        char want[160];
        if (ord >= r->nparams || ord >= KMETA_MAX_PARAMS) {
            viol(rep, "C10", name, "binding %u: ordinal %u out of range", i, ord);
            continue;
        }
        p = &r->params[ord];
        {
            char wantv[176];
            snprintf(want, sizeof want,
                     "layout(std430, binding = %u) %sbuffer Buf%u { %s b%u[]; };",
                     i, (p->flags & KMETA_PARAM_READONLY) ? "readonly " : "",
                     i, elem_decl_name(p->elem_base), i);
            snprintf(wantv, sizeof wantv,
                     "layout(std430, binding = %u) %svolatile buffer Buf%u { %s b%u[]; };",
                     i, (p->flags & KMETA_PARAM_READONLY) ? "readonly " : "",
                     i, elem_decl_name(p->elem_base), i);
            if (!strstr(text, want) && !strstr(text, wantv))
                viol(rep, "C10", name, "binding %u: missing/mismatched '%s'", i, want);
        }
    }
    if (count_occurs(text, "buffer Buf") != r->pointer_count)
        viol(rep, "C10", name, "%u Buf declarations != pointer_count %u",
             count_occurs(text, "buffer Buf"), r->pointer_count);

    /* C11: scalar uniform agreement + uniform closure */
    for (i = 0; i < r->nparams && i < KMETA_MAX_PARAMS; i++) {
        const struct kmeta_param *p = &r->params[i];
        char want[48];
        if (p->kind != KMETA_ARG_SCALAR) continue;
        snprintf(want, sizeof want, "uniform %s p%u;",
                 elem_decl_name(p->elem_base), i);
        if (!strstr(text, want)) {
            /* bool scalars keep GLSL bool (codegen tname); UINT covers both */
            if (p->elem_base == KMETA_ELEM_UINT) {
                snprintf(want, sizeof want, "uniform bool p%u;", i);
                if (strstr(text, want)) continue;
            }
            viol(rep, "C11", name, "scalar %u: missing/mismatched '%s'", i, want);
        }
    }
    if (count_lines(text, "uniform ") != r->scalar_count + 7u)
        viol(rep, "C11", name, "%u uniform declarations != scalar_count+7 (%u)",
             count_lines(text, "uniform "), r->scalar_count + 7u);

    /* C12: builtin-use flag agreement */
    if ((strstr(text, "uvec3(u_gdimx, u_gdimy, u_gdimz)") != NULL) !=
        (r->grid_dim_present != 0))
        viol(rep, "C12", name, "grid_dim_present %u but GLSL gridDim reads %s",
             r->grid_dim_present,
             strstr(text, "uvec3(u_gdimx") ? "present" : "absent");
    if ((strstr(text, "uvec3(u_bdimx, u_bdimy, u_bdimz)") != NULL) !=
        (r->block_dim_present != 0))
        viol(rep, "C12", name, "block_dim_present %u but GLSL blockDim reads %s",
             r->block_dim_present,
             strstr(text, "uvec3(u_bdimx") ? "present" : "absent");
    if ((strstr(text, "u_null_mask &") != NULL) != (r->null_mask_present != 0))
        viol(rep, "C12", name, "null_mask_present %u but GLSL null tests %s",
             r->null_mask_present,
             strstr(text, "u_null_mask &") ? "present" : "absent");

    /* C13: null-mask bit domain */
    {
        uint32_t cap = (r->pointer_count >= 32u) ? 0xffffffffu
                       : ((1u << r->pointer_count) - 1u);
        const char *p = text;
        while ((p = strstr(p, "u_null_mask & 0x")) != NULL) {
            uint32_t mask = 0;
            const char *h = p + 16;
            unsigned nd = 0;
            while ((*h >= '0' && *h <= '9') || (*h >= 'a' && *h <= 'f') ||
                   (*h >= 'A' && *h <= 'F')) {
                unsigned d = (*h <= '9') ? (unsigned)(*h - '0')
                           : (unsigned)((*h | 32) - 'a' + 10);
                mask = (mask << 4) | d;
                nd++;
                h++;
            }
            if (nd == 0 || mask == 0 || mask > cap)
                viol(rep, "C13", name, "null mask 0x%x outside %u-bit domain",
                     mask, r->pointer_count);
            p = h;
        }
    }

    /* C14: shared budget agreement */
    {
        uint64_t sum = 0;
        int bad = 0;
        const char *p = text;
        for (;;) {
            if (!strncmp(p, "shared ", 7)) {
                char type[32];
                const char *t = p + 7, *e;
                unsigned len = 0, nt = 0;
                int tb;
                while (*t == ' ') t++;
                e = t;
                while (*e && *e != ' ' && *e != '\n' && nt < sizeof type - 1) {
                    type[nt++] = *e++;
                }
                type[nt] = 0;
                e = strchr(e, '[');
                if (!e || sscanf(e + 1, "%u", &len) != 1) {
                    viol(rep, "C14", name, "unparseable shared declaration");
                    bad = 1;
                } else if ((tb = shared_type_bytes(type)) < 0) {
                    viol(rep, "C14", name, "unknown shared type '%s'", type);
                    bad = 1;
                } else {
                    sum += (uint64_t)tb * len;
                }
            }
            p = strchr(p, '\n');
            if (!p) break;
            p++;
        }
        if (!bad && sum != r->shared_size)
            viol(rep, "C14", name, "GLSL shared bytes %llu != meta %u",
                 (unsigned long long)sum, r->shared_size);
    }

    /* C15: shuffle agreement */
    {
        int uses = strstr(text, "subgroupShuffle") != NULL;
        if (uses != (r->uses_shuffle != 0))
            viol(rep, "C15", name, "uses_shuffle %u but GLSL shuffle calls %s",
                 r->uses_shuffle, uses ? "present" : "absent");
        if (uses && !strstr(text,
            "#extension GL_KHR_shader_subgroup_shuffle : require"))
            viol(rep, "C15", name, "shuffle without the subgroup extension");
    }
}

/* ---- entry point ------------------------------------------------------------ */

unsigned kmeta_contract_check(const uint8_t *sc, size_t n,
                              struct kmeta_contract_report *rep)
{
    struct kmeta_header h;
    const uint8_t *recs, *payload;
    size_t payload_n, expect_off = 0;
    unsigned ki;

    if (rep) memset(rep, 0, sizeof *rep);
    if (!sc || n < sizeof h) {
        viol(rep, "C01", "", "blob smaller than kmeta_header");
        return rep ? rep->nviolations : 1u;
    }
    memcpy(&h, sc, sizeof h);

    /* C01: header well-formedness */
    if (h.magic != KMETA_MAGIC)
        viol(rep, "C01", "", "magic 0x%x != 0x%x", h.magic, KMETA_MAGIC);
    if (h.version != KMETA_VERSION)
        viol(rep, "C01", "", "version %u != %u", h.version, KMETA_VERSION);
    if (h.header_bytes != sizeof h)
        viol(rep, "C01", "", "header_bytes %u != %u",
             h.header_bytes, (unsigned)sizeof h);
    if (h.kernel_count == 0)
        viol(rep, "C01", "", "kernel_count == 0");
    if (h.total_bytes != n)
        viol(rep, "C01", "", "total_bytes %u != blob %zu", h.total_bytes, n);
    if (h.kernel_count == 0 ||
        n < sizeof h + (size_t)h.kernel_count * sizeof(struct kmeta_kernel)) {
        viol(rep, "C01", "", "blob too small for %u records", h.kernel_count);
        return rep ? rep->nviolations : 1u;   /* framing unsafe: stop here */
    }

    recs = sc + sizeof h;
    payload = recs + (size_t)h.kernel_count * sizeof(struct kmeta_kernel);
    payload_n = n - (size_t)(payload - sc);

    for (ki = 0; ki < h.kernel_count; ki++) {
        struct kmeta_kernel r;
        char name[KMETA_NAME_MAX + 1];
        const uint8_t *text;
        char *buf;
        int framed = 1;

        memcpy(&r, recs + (size_t)ki * sizeof r, sizeof r);
        memcpy(name, r.name, KMETA_NAME_MAX);
        name[KMETA_NAME_MAX] = 0;

        check_identity(rep, &r, ki, recs, h.kernel_count);
        check_params(rep, &r, name);

        /* C02: payload framing (also gates every text rule) */
        if (r.glsl_bytes == 0) {
            viol(rep, "C02", name, "glsl_bytes == 0");
            framed = 0;
        }
        if (r.glsl_offset != expect_off) {
            viol(rep, "C02", name, "glsl_offset %u != stride %zu",
                 r.glsl_offset, expect_off);
            framed = 0;
        }
        if ((size_t)r.glsl_offset + r.glsl_bytes + 1u > payload_n) {
            viol(rep, "C02", name, "glsl [%u,+%u] outside payload %zu",
                 r.glsl_offset, r.glsl_bytes, payload_n);
            framed = 0;
        }
        if (framed) {
            text = payload + r.glsl_offset;
            if (text[r.glsl_bytes] != 0) {
                viol(rep, "C02", name, "GLSL text not NUL-terminated");
                framed = 0;
            } else if (strncmp((const char *)text, "#version 310 es", 15) &&
                       strncmp((const char *)text, "#version 320 es", 15)) {
                viol(rep, "C02", name,
                     "GLSL does not start with '#version 310 es' or '#version 320 es'");
                framed = 0;
            }
        }
        expect_off += ((size_t)r.glsl_bytes + 1u + 3u) & ~(size_t)3u;

        if (!framed) continue;
        text = payload + r.glsl_offset;
        buf = (char *)malloc((size_t)r.glsl_bytes + 1u);
        if (!buf) {
            viol(rep, "C02", name, "out of memory copying GLSL text");
            continue;
        }
        memcpy(buf, text, r.glsl_bytes);
        buf[r.glsl_bytes] = 0;
        check_text(rep, &r, name, buf);
        free(buf);
    }

    if (expect_off != payload_n)
        viol(rep, "C02", "", "payload %zu bytes != stride total %zu",
             payload_n, expect_off);

    return rep ? rep->nviolations : 0u;
}