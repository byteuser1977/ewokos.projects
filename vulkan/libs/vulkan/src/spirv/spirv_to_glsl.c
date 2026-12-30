/*
 * spirv_to_glsl.c - the SPIR-V -> GLSL-ES-3.10 transpiler (see spirv_to_glsl.h).
 * It walks one entry point of a parsed spirv_module and emits a verbatim shader
 * the on-device mesa compiler accepts, covering the GPU-friendly subset and
 * DECLINING everything else (a declined entry stays on the software device, so
 * declining only ever costs speed, never correctness).
 *
 * Translation model: SPIR-V is SSA, GLSL is not, so the transpiler lowers out of
 * SSA.  Every result id becomes a mutable local named "v<id>" declared at its
 * definition; OpPhi results are declared at the top of main() and each phi
 * operand pair becomes an explicit "v<res> = v<val>;" copy at the end of the
 * matching predecessor block.  Structured control flow (OpSelectionMerge /
 * OpLoopMerge) is reconstructed into if/else and for(;;)/break; anything that
 * needs edge splitting or a break/continue escape is declined.  Access chains
 * are folded into GLSL lvalue expressions (block.data[i], v.x, m.k), so loads
 * and stores become plain reads/writes.
 */
#include "spirv_to_glsl.h"
#include "spirv_priv.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_BARRIERS 32
#define MAX_REGION_DEPTH 64

/* Kernel-generation modes (see spirv_to_geom_kernels).  GM_NONE is the plain
 * single-entry spirv_to_glsl() path; GM_XFORM/GM_RASTER redirect the interface
 * variables onto generated harness parameters instead of GLSL in/out. */
enum { GM_NONE = 0, GM_XFORM = 1, GM_RASTER = 2 };

/* One recorded graphics-stage interface variable (location in/out).  A struct
 * interface block (e.g. ImGui's `out struct { vec4 Color; vec2 UV; }`) is
 * recorded as ONE entry with is_struct set: its members are expanded onto
 * consecutive SPIR-V locations, matching spirv_interp.c fill_input. */
#define KIFACE_MAX_MEMBERS 8
typedef struct {
    uint32_t id;
    int      loc;
    uint32_t comps;      /* flat: component count; struct: unused            */
    char     tn[12];     /* flat: value type; struct: the struct type name    */
    char     pname[24];  /* generated harness parameter / local name          */
    int      is_struct;
    int      nmembers;
    uint32_t mcomps[KIFACE_MAX_MEMBERS];
    int      mloc[KIFACE_MAX_MEMBERS];
    char     mtn[KIFACE_MAX_MEMBERS][12];
    int      mvoff[KIFACE_MAX_MEMBERS];   /* raster: per-member vout offset   */
} kern_iface;

typedef struct {
    char     *buf;
    size_t    len, cap;
    int       declined;
    char      err[192];

    spirv_module      *m;
    const spirv_ep    *ep;
    spirv_func        *f;
    spirv_glsl_info   *info;

    char    **name;      /* id -> malloc'd GLSL read-name / lvalue (NULL lazy) */
    uint8_t  *is_ptr;    /* id -> 1 when name[] is a pointer lvalue            */
    uint8_t  *flat_var;  /* id -> 1 when it is a flattened UBO/push block      */
    uint8_t  *phi_dead;  /* OpPhi result id -> 1 when never referenced (DCE)   */
    uint8_t  *var_dead;  /* function OpVariable id -> 1 when never read (DCE)  */

    /* Struct VALUE types (a Shadertoy raymarcher's Grid / March records).  Their
     * GLSL declarations are accumulated in a side buffer and spliced in at the
     * header marker, because a struct type must be declared before every
     * function that mentions it while type_name() is first reached from deep
     * inside statement emission. */
    char     *sbuf;      /* pending "struct S<id> { ... };" declarations */
    size_t    slen, scap;
    uint8_t  *sdecl;     /* type id -> 1 once its declaration was emitted  */
    uint32_t  sdepth;    /* nesting guard while emitting one declaration  */

    /* Flattened UBO / push-constant members (kernel mode; see spirv_glsl_flat).
     * Accumulated during declaration, consulted by the access-chain resolver,
     * then copied into the caller's spirv_geom_layout. */
    spirv_glsl_flat flat[SPIRV_MAX_FLAT];
    int             nflat;

    uint32_t  barriers[MAX_BARRIERS];
    int       nbar;
    /* Enclosing-loop merge/continue labels: a branch onto one of these is a
     * structured break/continue, not an irregular escape. */
    uint32_t  loop_merge[MAX_BARRIERS], loop_cont[MAX_BARRIERS];
    int       nloop;
    int       depth;
    int       nssbo;

    /* ---- kernel-generation state (GM_XFORM / GM_RASTER only) ---- */
    int        mode;
    int        cpu;
    int        in_func;                    /* emitting a called helper body    */
    kern_iface kin[SPIRV_MAX_LOCATIONS];  int nkin;   /* inputs / varyings    */
    kern_iface kout[SPIRV_MAX_LOCATIONS]; int nkout;  /* VS outputs (varyings)*/
    int        has_position;               /* VS wrote gl_Position            */
    int        pos_block;                  /* position written via gl_PerVertex block */
    uint32_t   pos_block_member;           /* member index of gl_Position in that block */
    int        has_vertexid;               /* VS reads gl_VertexID            */
    int        has_fragcoord;              /* FS reads gl_FragCoord           */
    uint32_t   fragcoord_id;               /* its OpVariable id (fullscreen) */
    int        has_frontfacing;            /* FS reads gl_FrontFacing         */
    int        has_color;                  /* FS wrote a vec4 colour output   */
    int        nsampler;
    uint32_t   sampler_set[SPIRV_GEOM_MAX_SAMPLERS];
    uint32_t   sampler_binding[SPIRV_GEOM_MAX_SAMPLERS];
    int        soft_tex;                   /* SPIRV_GEOM_SOFT_TEX requested   */
    uint32_t   sampler_var[SPIRV_GEOM_MAX_SAMPLERS]; /* sampler OpVariable ids  */
} gctx;

static int decl(gctx *c, const char *why)
{
    if (!c->declined) {
        c->declined = 1;
        snprintf(c->err, sizeof(c->err), "%s", why);
    }
    return -1;
}
#define DECLINE(why) return decl(c, (why))

static void gf(gctx *c, const char *fmt, ...)
{
    va_list ap;
    int need;
    if (c->declined) return;
    va_start(ap, fmt);
    need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { decl(c, "format error"); return; }
    if (c->len + (size_t)need + 1 > c->cap) {
        size_t nc = c->cap ? c->cap : 1024;
        char *np;
        while (nc < c->len + (size_t)need + 1) nc *= 2;
        np = (char *)realloc(c->buf, nc);
        if (!np) { decl(c, "out of memory"); return; }
        c->buf = np; c->cap = nc;
    }
    va_start(ap, fmt);
    vsnprintf(c->buf + c->len, c->cap - c->len, fmt, ap);
    va_end(ap);
    c->len += (size_t)need;
}

static void indent(gctx *c, int ind)
{
    int i;
    for (i = 0; i < ind; i++) gf(c, "    ");
}

/* Append to the pending struct-declaration side buffer (see gctx.sbuf). */
static void gsf(gctx *c, const char *fmt, ...)
{
    va_list ap;
    int need;
    if (c->declined) return;
    va_start(ap, fmt);
    need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) { decl(c, "format error"); return; }
    if (c->slen + (size_t)need + 1 > c->scap) {
        size_t nc = c->scap ? c->scap : 512;
        char *np;
        while (nc < c->slen + (size_t)need + 1) nc *= 2;
        np = (char *)realloc(c->sbuf, nc);
        if (!np) { decl(c, "out of memory"); return; }
        c->sbuf = np; c->scap = nc;
    }
    va_start(ap, fmt);
    vsnprintf(c->sbuf + c->slen, c->scap - c->slen, fmt, ap);
    va_end(ap);
    c->slen += (size_t)need;
}

/* Where the pending struct declarations are spliced into the emitted GLSL.
 * Every generator writes it once, right after the precision header. */
#define STRUCT_MARK "/*@vkspi:structs@*/\n"

/* ---- name table ---------------------------------------------------------- */
static void set_name(gctx *c, uint32_t id, const char *s)
{
    if (id >= c->m->bound) return;
    free(c->name[id]);
    c->name[id] = (char *)malloc(strlen(s) + 1);
    if (c->name[id]) strcpy(c->name[id], s);
}

static uint32_t id_type(gctx *c, uint32_t id)
{
    int32_t di;
    if (id >= c->m->bound) return 0;
    di = c->m->def_at[id];
    if (di < 0) return 0;
    if (c->m->insns[di].wc >= 3) return c->m->insns[di].w[1];
    return 0;
}

static uint32_t struct_member_type(gctx *c, uint32_t struct_tid, uint32_t member)
{
    int32_t di;
    spirv_insn *in;
    if (struct_tid >= c->m->bound) return 0;
    di = c->m->def_at[struct_tid];
    if (di < 0) return 0;
    in = &c->m->insns[di];
    if (in->op != OpTypeStruct || 2 + member >= in->wc) return 0;
    return in->w[2 + member];
}

/* ---- type names ---------------------------------------------------------- */
static int type_name(gctx *c, uint32_t tid, char *out, size_t n);

/* GLSL type string for a value type, WITHOUT struct types: declines pointers,
 * structs, runtime arrays and any scalar width other than 32 bits.  Resource
 * declarations (SSBO / UBO / push / interface blocks) use this one, because
 * their layout comes from SPIR-V decorations rather than from a GLSL struct.
 * Returns 0 on success. */
static int type_name_raw(gctx *c, uint32_t tid, char *out, size_t n)
{
    spirv_type *t = spirv_type_find(c->m, tid);
    if (!t) return decl(c, "unknown type");
    switch (t->op) {
    case OpTypeVoid:  snprintf(out, n, "void"); return 0;
    case OpTypeBool:  snprintf(out, n, "bool"); return 0;
    case OpTypeInt:
        if (t->width != 32) return decl(c, "only 32-bit integers supported");
        snprintf(out, n, t->is_signed ? "int" : "uint");
        return 0;
    case OpTypeFloat:
        if (t->width != 32) return decl(c, "only 32-bit floats supported");
        snprintf(out, n, "float");
        return 0;
    case OpTypeVector: {
        char base[16];
        spirv_type *e = spirv_type_find(c->m, t->elem);
        const char *pfx;
        if (t->comps < 2 || t->comps > 4) return decl(c, "unsupported vector width");
        if (!e) return decl(c, "bad vector element");
        if (e->op == OpTypeFloat && e->width == 32) pfx = "vec";
        else if (e->op == OpTypeInt && e->width == 32) pfx = e->is_signed ? "ivec" : "uvec";
        else if (e->op == OpTypeBool) pfx = "bvec";
        else return decl(c, "unsupported vector element");
        snprintf(out, n, "%s%u", pfx, t->comps);
        (void)base;
        return 0;
    }
    case OpTypeMatrix: {
        spirv_type *col = spirv_type_find(c->m, t->elem);
        if (t->comps < 2 || t->comps > 4) return decl(c, "unsupported matrix size");
        if (!col || col->op != OpTypeVector || col->comps != t->comps)
            return decl(c, "only square float matrices supported");
        {
            spirv_type *ce = spirv_type_find(c->m, col->elem);
            if (!ce || ce->op != OpTypeFloat || ce->width != 32)
                return decl(c, "only float matrices supported");
        }
        snprintf(out, n, "mat%u", t->comps);
        return 0;
    }
    case OpTypeArray: {
        /* fixed-size array of a value type: "int[40]" etc.  GLSL has no array
         * assignment, so whole-array copies are lowered separately (see the
         * OpVariable/OpStore/OpLoad array cases in emit_stmt).  The element
         * type goes through the struct-aware type_name(), so an array of
         * structs names correctly too. */
        char base[32];
        if (t->count == 0) return decl(c, "runtime array outside a buffer");
        if (type_name(c, t->elem, base, sizeof base) != 0) return -1;
        snprintf(out, n, "%s[%u]", base, t->count);
        return 0;
    }
    default:
        return decl(c, "type is not a GLSL value");
    }
}

/* Emit (once) the GLSL declaration of struct value type `tid` into the side
 * buffer.  Nested struct members are declared first, so the accumulated order
 * is a valid dependency order.  A member may be a scalar, vector, matrix,
 * another struct or a fixed-size array; runtime arrays and pointers decline.
 * Returns 0 on success. */
static int ensure_struct(gctx *c, uint32_t tid)
{
    spirv_type *t;
    spirv_insn *in;
    int32_t di;
    uint32_t k, nm;

    if (tid >= c->m->bound) return decl(c, "bad struct type");
    if (c->sdecl && c->sdecl[tid]) return 0;
    di = c->m->def_at[tid];
    if (di < 0) return decl(c, "bad struct type");
    in = &c->m->insns[di];
    if (in->op != OpTypeStruct) return decl(c, "not a struct type");
    t = spirv_type_find(c->m, tid);
    nm = in->wc - 2;
    if (!t || nm == 0) return decl(c, "empty struct type");
    if (c->sdepth > 16) return decl(c, "struct nesting too deep");
    c->sdepth++;
    /* mark BEFORE the members: a type that (illegally) refers to itself must
     * not recurse forever */
    if (c->sdecl) c->sdecl[tid] = 1;
    for (k = 0; k < nm; k++) {
        spirv_type *mt = spirv_type_find(c->m, in->w[2 + k]);
        if (mt && mt->op == OpTypeStruct && ensure_struct(c, in->w[2 + k]) != 0) {
            c->sdepth--;
            return -1;
        }
    }
    gsf(c, "struct S%u {\n", tid);
    for (k = 0; k < nm; k++) {
        uint32_t mt = in->w[2 + k];
        spirv_type *mtt = spirv_type_find(c->m, mt);
        char tn[64];
        if (mtt && mtt->op == OpTypeArray) {
            char en[64];
            if (mtt->count == 0) { c->sdepth--; return decl(c, "runtime array struct member"); }
            if (type_name(c, mtt->elem, en, sizeof en) != 0) { c->sdepth--; return -1; }
            gsf(c, "    %s m%u[%u];\n", en, k, mtt->count);
            continue;
        }
        if (!mtt || mtt->op == OpTypeRuntimeArray || mtt->op == OpTypePointer) {
            c->sdepth--;
            return decl(c, "unsupported struct member type");
        }
        if (type_name(c, mt, tn, sizeof tn) != 0) { c->sdepth--; return -1; }
        gsf(c, "    %s m%u;\n", tn, k);
    }
    gsf(c, "};\n");
    c->sdepth--;
    return 0;
}

/* GLSL type string for a value type INCLUDING struct types: an OpTypeStruct
 * becomes "S<type id>" and its declaration is emitted into the side buffer on
 * first use.  Everything else defers to type_name_raw().  Returns 0 on success. */
static int type_name(gctx *c, uint32_t tid, char *out, size_t n)
{
    spirv_type *t = spirv_type_find(c->m, tid);
    if (t && t->op == OpTypeStruct) {
        if (ensure_struct(c, tid) != 0) return -1;
        snprintf(out, n, "S%u", tid);
        return 0;
    }
    return type_name_raw(c, tid, out, n);
}

/* GLSL zero-initialiser for a value type (OpConstantNull): a struct becomes a
 * constructor over its members' zero values, everything else the plain zero
 * literal.  Returns 0 on success. */
static int zero_value(gctx *c, uint32_t tid, char *out, size_t n)
{
    spirv_type *t = spirv_type_find(c->m, tid);
    char tn[64];
    if (!t) return decl(c, "unknown type");
    if (t->op == OpTypeArray) return decl(c, "array null constant unsupported");
    if (t->op == OpTypeStruct) {
        spirv_insn *in;
        int32_t di = (tid < c->m->bound) ? c->m->def_at[tid] : -1;
        uint32_t k, nm;
        size_t len;
        if (di < 0) return decl(c, "bad struct type");
        in = &c->m->insns[di];
        if (type_name(c, tid, tn, sizeof tn) != 0) return -1;
        len = (size_t)snprintf(out, n, "%s(", tn);
        if (len >= n) return decl(c, "constant literal too long");
        nm = in->wc - 2;
        for (k = 0; k < nm; k++) {
            char sub[96];
            size_t sl;
            if (zero_value(c, in->w[2 + k], sub, sizeof sub) != 0) return -1;
            sl = strlen(sub);
            if (len + sl + 3 >= n) return decl(c, "constant literal too long");
            if (k) { out[len++] = ','; out[len++] = ' '; }
            memcpy(out + len, sub, sl + 1);
            len += sl;
        }
        out[len++] = ')';
        out[len] = '\0';
        return 0;
    }
    if (type_name_raw(c, tid, tn, sizeof tn) != 0) return -1;
    if (strncmp(tn, "vec", 3) == 0 || strncmp(tn, "ivec", 4) == 0 ||
        strncmp(tn, "uvec", 4) == 0 || strncmp(tn, "bvec", 4) == 0 ||
        strncmp(tn, "mat", 3) == 0)
        snprintf(out, n, "%s(0.0)", tn);
    else if (strcmp(tn, "uint") == 0) snprintf(out, n, "0u");
    else if (strcmp(tn, "bool") == 0) snprintf(out, n, "false");
    else if (strcmp(tn, "float") == 0) snprintf(out, n, "0.0");
    else snprintf(out, n, "0");
    return 0;
}

/* Replace the header marker with the pending struct declarations (dropping the
 * marker when the module declared none) and hand back the final buffer.
 * Returns NULL only on allocation failure (c->declined is then set and c->buf
 * is left for the caller to free). */
static char *splice_structs(gctx *c)
{
    char *mark, *np;
    size_t mlen = sizeof(STRUCT_MARK) - 1;
    size_t pre, post, total;

    if (!c->buf) return NULL;
    mark = strstr(c->buf, STRUCT_MARK);
    if (!mark) return c->buf;   /* no marker written: nothing to splice */
    pre = (size_t)(mark - c->buf);
    post = c->len - pre - mlen;
    total = pre + c->slen + post + 1;
    np = (char *)malloc(total);
    if (!np) { decl(c, "out of memory"); return NULL; }
    memcpy(np, c->buf, pre);
    if (c->slen) memcpy(np + pre, c->sbuf, c->slen);
    memcpy(np + pre + c->slen, mark + mlen, post);
    np[total - 1] = '\0';
    free(c->buf);
    c->buf = np;
    c->len = pre + c->slen + post;
    c->cap = total;
    return c->buf;
}

/* ---- constant literals --------------------------------------------------- */
static int fmt_float(gctx *c, uint32_t bits, char *out, size_t n)
{
    float f;
    memcpy(&f, &bits, 4);
    if (!isfinite(f)) return decl(c, "non-finite float constant");
    snprintf(out, n, "%.9g", (double)f);
    if (!strpbrk(out, ".eE")) {
        size_t l = strlen(out);
        if (l + 3 <= n) { out[l] = '.'; out[l + 1] = '0'; out[l + 2] = '\0'; }
    }
    return 0;
}

/* Build (and cache) the GLSL read-name for id: a literal for constants, else
 * "v<id>".  Pointer ids already have their lvalue registered by the time they
 * are referenced. */
static const char *idname(gctx *c, uint32_t id)
{
    int32_t di;
    spirv_insn *in;
    char tmp[256];

    if (id >= c->m->bound) { decl(c, "id out of range"); return "?"; }
    if (c->name[id]) return c->name[id];

    di = c->m->def_at[id];
    if (di < 0) { snprintf(tmp, sizeof tmp, "v%u", id); set_name(c, id, tmp); return c->name[id]; }
    in = &c->m->insns[di];

    switch (in->op) {
    case OpConstantTrue:  set_name(c, id, "true");  return c->name[id];
    case OpConstantFalse: set_name(c, id, "false"); return c->name[id];
    case OpConstantNull: {
        if (zero_value(c, in->w[1], tmp, sizeof tmp) != 0) return "?";
        set_name(c, id, tmp);
        return c->name[id];
    }
    case OpConstant: {
        spirv_type *t = spirv_type_find(c->m, in->w[1]);
        if (!t || in->wc < 4) { decl(c, "bad constant"); return "?"; }
        if (t->op == OpTypeFloat) {
            if (fmt_float(c, in->w[3], tmp, sizeof tmp) != 0) return "?";
        } else if (t->op == OpTypeInt) {
            if (t->width != 32) { decl(c, "only 32-bit constants"); return "?"; }
            if (t->is_signed) snprintf(tmp, sizeof tmp, "%d", (int32_t)in->w[3]);
            else snprintf(tmp, sizeof tmp, "%uu", in->w[3]);
        } else { decl(c, "unsupported constant type"); return "?"; }
        set_name(c, id, tmp);
        return c->name[id];
    }
    case OpConstantComposite: {
        char tn[32];
        spirv_type *t = spirv_type_find(c->m, in->w[1]);
        uint32_t k;
        char acc[256];
        size_t len;
        /* a struct constant is a GLSL struct constructor, exactly like a
         * vector/matrix one */
        if (!t || (t->op != OpTypeVector && t->op != OpTypeMatrix &&
                   t->op != OpTypeStruct))
            { decl(c, "unsupported composite constant"); return "?"; }
        if (type_name(c, in->w[1], tn, sizeof tn) != 0) return "?";
        len = (size_t)snprintf(acc, sizeof acc, "%s(", tn);
        if (len >= sizeof acc) { decl(c, "constant literal too long"); return "?"; }
        for (k = 3; k < in->wc; k++) {
            const char *e = idname(c, in->w[k]);
            int w2;
            if (c->declined) return "?";
            w2 = snprintf(acc + len, sizeof acc - len, "%s%s", (k > 3) ? ", " : "", e);
            if (w2 < 0 || (size_t)w2 >= sizeof acc - len) {
                decl(c, "constant literal too long"); return "?";
            }
            len += (size_t)w2;
        }
        if (len + 2 > sizeof acc) { decl(c, "constant literal too long"); return "?"; }
        acc[len++] = ')';
        acc[len] = '\0';
        set_name(c, id, acc);
        return c->name[id];
    }
    default:
        snprintf(tmp, sizeof tmp, "v%u", id);
        set_name(c, id, tmp);
        return c->name[id];
    }
}

/* ---- access chains -> lvalues -------------------------------------------- */
static const char *swz = "xyzw";

/* Append the member selector for struct member `k` of struct type `stid`. */
static void member_sel(gctx *c, uint32_t stid, uint32_t k, char *out, size_t n)
{
    uint32_t mt = struct_member_type(c, stid, k);
    spirv_type *t = spirv_type_find(c->m, mt);
    if (t && t->op == OpTypeRuntimeArray) snprintf(out, n, ".data");
    else snprintf(out, n, ".m%u", k);
}

/* Build the GLSL lvalue for an access chain.  base_name is the lvalue of the
 * pointer base; cur_tid is the type the base points at.  Returns a malloc'd
 * string (caller stores it) or NULL on decline. */
static char *build_access_chain(gctx *c, const char *base_name, uint32_t cur_tid,
                                const uint32_t *idx, uint32_t nidx)
{
    char acc[256];
    uint32_t i;
    size_t len;
    int an = snprintf(acc, sizeof acc, "%s", base_name);
    if (an < 0 || (size_t)an >= sizeof acc) { decl(c, "lvalue too long"); return NULL; }
    len = (size_t)an;
    for (i = 0; i < nidx; i++) {
        spirv_type *t = spirv_type_find(c->m, cur_tid);
        char piece[64];
        int32_t di = (idx[i] < c->m->bound) ? c->m->def_at[idx[i]] : -1;
        if (!t) { decl(c, "access chain: bad type"); return NULL; }
        if (t->op == OpTypeStruct) {
            if (di < 0 || c->m->insns[di].op != OpConstant)
                { decl(c, "non-constant struct index"); return NULL; }
            member_sel(c, cur_tid, c->m->insns[di].w[3], piece, sizeof piece);
            cur_tid = struct_member_type(c, cur_tid, c->m->insns[di].w[3]);
        } else if (t->op == OpTypeRuntimeArray || t->op == OpTypeArray) {
            snprintf(piece, sizeof piece, "[%s]", idname(c, idx[i]));
            cur_tid = t->elem;
        } else if (t->op == OpTypeVector) {
            /* a constant index is a swizzle; a dynamic one (`v[axis] = x`) is
             * GLSL's own vector subscript, exactly like the array/matrix case */
            if (di >= 0 && c->m->insns[di].op == OpConstant) {
                uint32_t k = c->m->insns[di].w[3];
                if (k > 3) { decl(c, "vector index out of range"); return NULL; }
                snprintf(piece, sizeof piece, ".%c", swz[k]);
            } else {
                snprintf(piece, sizeof piece, "[%s]", idname(c, idx[i]));
            }
            cur_tid = t->elem;
        } else if (t->op == OpTypeMatrix) {
            snprintf(piece, sizeof piece, "[%s]", idname(c, idx[i]));
            cur_tid = t->elem;
        } else {
            decl(c, "access chain into unsupported type");
            return NULL;
        }
        if (c->declined) return NULL;
        an = snprintf(acc + len, sizeof acc - len, "%s", piece);
        if (an < 0 || (size_t)an >= sizeof acc - len) { decl(c, "lvalue too long"); return NULL; }
        len += (size_t)an;
    }
    return strdup(acc);
}

/* ---- resource / interface declarations ----------------------------------- */
static int add_binding(gctx *c, uint32_t set, uint32_t binding, spirv_res_kind kind,
                       const char *name)
{
    spirv_glsl_binding *b;
    if (c->info->num_bindings >= SPIRV_MAX_BINDINGS) return decl(c, "too many bindings");
    b = &c->info->bindings[c->info->num_bindings++];
    b->set = set; b->binding_src = binding; b->kind = kind; b->binding = binding;
    snprintf(b->name, sizeof b->name, "%s", name);
    return 0;
}

/* Emit the SSBO block body for a StorageBuffer struct type.  Only a trailing
 * runtime array of scalars/vectors, or a flat list of scalar/vector members, is
 * supported. */
static int emit_ssbo_struct(gctx *c, uint32_t struct_tid)
{
    int32_t di = c->m->def_at[struct_tid];
    spirv_insn *in;
    uint32_t k, nm;
    if (struct_tid >= c->m->bound || di < 0) return decl(c, "bad SSBO struct");
    in = &c->m->insns[di];
    if (in->op != OpTypeStruct) return decl(c, "SSBO base is not a struct");
    nm = in->wc - 2;
    gf(c, " {\n");
    for (k = 0; k < nm; k++) {
        uint32_t mt = in->w[2 + k];
        spirv_type *t = spirv_type_find(c->m, mt);
        char tn[32];
        if (t && t->op == OpTypeRuntimeArray) {
            if (type_name_raw(c, t->elem, tn, sizeof tn) != 0) return -1;
            gf(c, "    %s data[];\n", tn);
        } else {
            if (type_name_raw(c, mt, tn, sizeof tn) != 0)
                return decl(c, "unsupported SSBO member type");
            gf(c, "    %s m%u;\n", tn, k);
        }
    }
    gf(c, "}");
    return 0;
}

static int map_builtin_name(gctx *c, uint32_t builtin, int is_output,
                            char *out, size_t n)
{
    switch (builtin) {
    case BiGlobalInvocationId: snprintf(out, n, "gl_GlobalInvocationID"); return 0;
    case BiLocalInvocationId:  snprintf(out, n, "gl_LocalInvocationID"); return 0;
    case BiWorkgroupId:        snprintf(out, n, "gl_WorkGroupID"); return 0;
    case BiNumWorkgroups:      snprintf(out, n, "gl_NumWorkGroups"); return 0;
    case BiLocalInvocationIndex: snprintf(out, n, "gl_LocalInvocationIndex"); return 0;
    case BiWorkgroupSize:      snprintf(out, n, "gl_WorkGroupSize"); return 0;
    case BiVertexIndex:        snprintf(out, n, "gl_VertexID"); return 0;
    case BiInstanceIndex:      snprintf(out, n, "gl_InstanceID"); return 0;
    case BiFragCoord:          snprintf(out, n, "gl_FragCoord"); return 0;
    case BiFrontFacing:        snprintf(out, n, "gl_FrontFacing"); return 0;
    case BiPosition:
        if (!is_output) return decl(c, "Position as an input");
        snprintf(out, n, "gl_Position"); return 0;
    case BiPointSize:
        if (!is_output) return decl(c, "PointSize as an input");
        snprintf(out, n, "gl_PointSize"); return 0;
    default: return decl(c, "unsupported built-in");
    }
}

static int flatten_block(gctx *c, uint32_t id, uint32_t struct_tid,
                         int set, int binding, int is_push);
static int declare_pervertex_block(gctx *c, uint32_t id, uint32_t struct_tid);
static int iface_float_comps(gctx *c, uint32_t tid, uint32_t *comps);

/* Declare one module-scope OpVariable (resource / interface).  Returns 0 ok. */
static int declare_global_var(gctx *c, const spirv_insn *in)
{
    uint32_t ptrtype = in->w[1], id = in->w[2];
    uint32_t storage = (in->wc >= 4) ? in->w[3] : 0;
    spirv_type *pt = spirv_type_find(c->m, ptrtype);
    uint32_t pointee = pt ? pt->elem : 0;
    spirv_type *bt;
    int set = spirv_deco_int(c->m, id, 0xffffffffu, DecoDescriptorSet, 0);
    int binding = spirv_deco_int(c->m, id, 0xffffffffu, DecoBinding, -1);
    int loc = spirv_deco_int(c->m, id, 0xffffffffu, DecoLocation, -1);
    int builtin = spirv_deco_int(c->m, id, 0xffffffffu, DecoBuiltIn, -1);
    char nm[64], tn[32];
    char tmp[128];

    if (!pt) return decl(c, "bad variable pointer type");
    bt = spirv_type_find(c->m, pointee);

    /* glslang emits SSBOs in the legacy Vulkan style: storage class Uniform
     * with a BufferBlock-decorated pointee struct.  Reclassify exactly as
     * spirv_entry_bindings does, so standard glslang output is accepted. */
    if (storage == SC_Uniform &&
        spirv_deco_find(c->m, pointee, 0xffffffffu, DecoBufferBlock) != NULL)
        storage = SC_StorageBuffer;

    switch (storage) {
    case SC_Input:
    case SC_Output: {
        int is_out = (storage == SC_Output);
        if (builtin >= 0) {
            if (map_builtin_name(c, (uint32_t)builtin, is_out, nm, sizeof nm) != 0) return -1;
            set_name(c, id, nm);
            c->is_ptr[id] = 1;
            return 0;
        }
        if (c->cpu && is_out && loc < 0 && bt && bt->op == OpTypeStruct &&
            c->ep->exec_model == SPIRV_EXEC_VERTEX) {
            if (declare_pervertex_block(c, id, pointee) != 0) return -1;
            gf(c, "vkPerVertex_t vkPerVertex;\n");
            return 0;
        }
        if (c->cpu && bt && bt->op == OpTypeStruct) {
            /* Struct interface block (e.g. ImGui's `{vec4 Color; vec2 UV;}`):
             * flatten to one harness variable per member, exactly the
             * consecutive-location mapping spirv_interp.c fill_input /
             * copyback_outputs uses.  Member access chains resolve through the
             * same c->flat registry as flattened UBO/push members. */
            uint32_t mj, nmemb = bt->nmembers;
            int l = loc;
            if (l < 0)
                l = spirv_deco_int(c->m, pointee, 0, DecoLocation, -1);
            if (l < 0) return decl(c, "interface block without a location");
            if (nmemb == 0 || nmemb > SPIRV_MAX_LOCATIONS)
                return decl(c, "interface block member count unsupported");
            for (mj = 0; mj < nmemb; mj++) {
                uint32_t mt = struct_member_type(c, pointee, mj);
                uint32_t mc = 0;
                spirv_glsl_flat *fl;
                if (iface_float_comps(c, mt, &mc) != 0) return -1;
                if (type_name_raw(c, mt, tn, sizeof tn) != 0) return -1;
                if (spirv_deco_find(c->m, pointee, mj, DecoFlat))
                    return decl(c, "flat interface requires provoking-vertex interpolation");
                if (c->nflat >= SPIRV_MAX_FLAT)
                    return decl(c, "too many interface members");
                snprintf(nm, sizeof nm, "%s%d",
                    c->ep->exec_model == SPIRV_EXEC_VERTEX && !is_out ? "attr" :
                    c->ep->exec_model == SPIRV_EXEC_FRAGMENT && is_out ? "color" : "vary", l);
                gf(c, "layout(location = %d) %s %s %s;\n", l, is_out ? "out" : "in", tn, nm);
                fl = &c->flat[c->nflat++];
                memset(fl, 0, sizeof(*fl));
                snprintf(fl->name, sizeof fl->name, "%s", nm);
                fl->var = id; fl->member = mj; fl->comps = mc;
                if (is_out) {
                    if (c->info->num_outputs < SPIRV_MAX_LOCATIONS)
                        c->info->out_locations[c->info->num_outputs++] = (uint32_t)l;
                } else {
                    if (c->info->num_inputs < SPIRV_MAX_LOCATIONS)
                        c->info->in_locations[c->info->num_inputs++] = (uint32_t)l;
                }
                l++;
            }
            set_name(c, id, "");   /* sentinel: only an access-chain base */
            if (c->flat_var) c->flat_var[id] = 1;
            c->is_ptr[id] = 1;
            return 0;
        }
        if (loc < 0) return decl(c, "interface variable without a location");
        if (type_name_raw(c, pointee, tn, sizeof tn) != 0) return -1;
        if (c->cpu)
            snprintf(nm, sizeof nm, "%s%d",
                c->ep->exec_model == SPIRV_EXEC_VERTEX && !is_out ? "attr" :
                c->ep->exec_model == SPIRV_EXEC_FRAGMENT && is_out ? "color" : "vary", loc);
        else
            snprintf(nm, sizeof nm, "v%u", id);
        if (c->cpu && spirv_deco_find(c->m, id, 0xffffffffu, DecoFlat))
            return decl(c, "flat interface requires provoking-vertex interpolation");
        gf(c, "layout(location = %d) %s %s %s;\n", loc, is_out ? "out" : "in", tn, nm);
        set_name(c, id, nm);
        c->is_ptr[id] = 1;
        if (is_out) {
            if (c->info->num_outputs < SPIRV_MAX_LOCATIONS)
                c->info->out_locations[c->info->num_outputs++] = (uint32_t)loc;
        } else {
            if (c->info->num_inputs < SPIRV_MAX_LOCATIONS)
                c->info->in_locations[c->info->num_inputs++] = (uint32_t)loc;
        }
        return 0;
    }
    case SC_StorageBuffer: {
        if (set != 0) return decl(c, "descriptor set != 0 unsupported on GPU path");
        if (binding < 0) return decl(c, "SSBO without a binding");
        if (c->nssbo >= SPIRV_GLSL_MAX_SSBO) return decl(c, "more than 4 storage buffers");
        /* The GLSL binding point is the FLATTENED sequential SSBO slot, not the
         * raw Vulkan descriptor binding: the daemon resolves the dispatch's
         * args[] canvases into the compiled program's QUNIFORM_SSBO_OFFSET slots
         * positionally (args[i] -> the i-th binding), exactly the contract the
         * OpenCL path relies on.  binding_src below keeps the Vulkan descriptor
         * binding so the GPU backend can match it against the bound descriptor
         * set. */
        snprintf(nm, sizeof nm, "ssbo%d", c->nssbo);
        gf(c, "layout(std430, binding = %d) buffer Ssbo%d", c->nssbo, c->nssbo);
        if (emit_ssbo_struct(c, pointee) != 0) return -1;
        gf(c, " %s;\n", nm);
        set_name(c, id, nm);
        c->is_ptr[id] = 1;
        if (add_binding(c, (uint32_t)set, (uint32_t)binding, SPIRV_RES_STORAGE_BUFFER, nm) != 0)
            return -1;
        c->info->bindings[c->info->num_bindings - 1].binding = (uint32_t)c->nssbo;
        c->nssbo++;
        return 0;
    }
    case SC_UniformConstant: {
        if (set != 0) return decl(c, "descriptor set != 0 unsupported on GPU path");
        if (binding < 0) return decl(c, "sampler/image without a binding");
        if (!bt) return decl(c, "bad uniform-constant type");
        snprintf(nm, sizeof nm, "v%u", id);
        if (bt->op == OpTypeSampledImage || bt->op == OpTypeImage) {
            /* only 2D float sampling is expressible on the fixed V3D path */
            gf(c, "layout(binding = %d) uniform sampler2D %s;\n", binding, nm);
            if (add_binding(c, (uint32_t)set, (uint32_t)binding,
                            SPIRV_RES_COMBINED_IMAGE_SAMPLER, nm) != 0) return -1;
        } else if (bt->op == OpTypeSampler) {
            return decl(c, "separate sampler unsupported");
        } else {
            return decl(c, "unsupported uniform-constant type");
        }
        set_name(c, id, nm);
        c->is_ptr[id] = 1;
        return 0;
    }
    case SC_Uniform:
    case SC_PushConstant:
        if (c->cpu) {
            if (storage == SC_Uniform && binding < 0)
                return decl(c, "uniform buffer without binding");
            return flatten_block(c, id, pointee, set, binding, storage == SC_PushConstant);
        }
        return decl(c, "UBO/push constants unsupported on raw GPU path");
    case SC_Workgroup:    return decl(c, "workgroup shared memory unsupported");
    case SC_Private:
        /* module-scope private: emit as a main-local below (rare). */
        if (type_name_raw(c, pointee, tn, sizeof tn) != 0) return -1;
        snprintf(tmp, sizeof tmp, "v%u", id);
        gf(c, "/* private */ ");
        set_name(c, id, tmp);
        c->is_ptr[id] = 1;
        return 0;
    default:
        return decl(c, "unsupported storage class");
    }
}

/* ---- statement emission -------------------------------------------------- */
static int assign_start(gctx *c, const spirv_insn *in, int ind)
{
    char tn[32];
    if (type_name(c, in->w[1], tn, sizeof tn) != 0) return -1;
    indent(c, ind);
    gf(c, "%s v%u = ", tn, in->w[2]);
    return 0;
}

/* Whole-array store lowering: GLSL ES 3.10 has neither array assignment nor
 * array constructors, so an OpStore of an entire fixed array is unrolled into
 * per-element writes.  Supported sources: an OpConstantComposite array, or an
 * OpBitcast between a vector and an array of the same total width (glslang's
 * int[4](vec4) idiom).  Anything else declines. */
static int emit_array_store(gctx *c, uint32_t ptr, uint32_t val, int ind)
{
    spirv_type *pt = spirv_type_find(c->m, id_type(c, ptr));
    spirv_type *at = pt ? spirv_type_find(c->m, pt->elem) : NULL;
    int32_t dv = (val < c->m->bound) ? c->m->def_at[val] : -1;
    const spirv_insn *vin;
    uint32_t k;
    if (!at || at->op != OpTypeArray || at->count == 0)
        return decl(c, "array store: bad destination");
    if (dv < 0) return decl(c, "array store: bad source");
    vin = &c->m->insns[dv];
    if (vin->op == OpConstantComposite) {
        if (vin->wc - 3 != at->count) return decl(c, "array store: size mismatch");
        for (k = 0; k < at->count; k++) {
            indent(c, ind);
            gf(c, "%s[%u] = %s;\n", idname(c, ptr), k, idname(c, vin->w[3 + k]));
        }
        return 0;
    }
    if (vin->op == OpBitcast) {
        spirv_type *st = spirv_type_find(c->m, id_type(c, vin->w[3]));
        spirv_type *se = st ? spirv_type_find(c->m, st->elem) : NULL;
        spirv_type *ae = spirv_type_find(c->m, at->elem);
        uint32_t sw = st ? st->comps : 0;
        if (!st || st->op != OpTypeVector || sw != at->count || !se || !ae ||
            se->op != ae->op || se->width != ae->width)
            return decl(c, "array store: unsupported bitcast source");
        for (k = 0; k < at->count; k++) {
            indent(c, ind);
            gf(c, "%s[%u] = %s(%s.%c);\n", idname(c, ptr), k,
               ae->op == OpTypeFloat ? "float" : (ae->is_signed ? "int" : "uint"),
               idname(c, vin->w[3]), swz[k]);
        }
        return 0;
    }
    return decl(c, "whole-array copy unsupported");
}

static const char *binop_str(uint32_t op)
{
    switch (op) {
    case OpIAdd: case OpFAdd: return "+";
    case OpISub: case OpFSub: return "-";
    case OpIMul: case OpFMul: return "*";
    case OpSDiv: case OpUDiv: case OpFDiv: return "/";
    case OpSRem: case OpSMod: case OpUMod: return "%";
    case OpBitwiseAnd: return "&";
    case OpBitwiseOr:  return "|";
    case OpBitwiseXor: return "^";
    case OpShiftLeftLogical: return "<<";
    case OpShiftRightLogical: case OpShiftRightArithmetic: return ">>";
    case OpLogicalAnd: return "&&";
    case OpLogicalOr:  return "||";
    case OpLogicalEqual: case OpIEqual: case OpFOrdEqual: case OpFUnordEqual: return "==";
    case OpLogicalNotEqual: case OpINotEqual: case OpFOrdNotEqual: case OpFUnordNotEqual: return "!=";
    case OpSLessThan: case OpULessThan: case OpFOrdLessThan: case OpFUnordLessThan: return "<";
    case OpSGreaterThan: case OpUGreaterThan: case OpFOrdGreaterThan: case OpFUnordGreaterThan: return ">";
    case OpSLessThanEqual: case OpULessThanEqual: case OpFOrdLessThanEqual: case OpFUnordLessThanEqual: return "<=";
    case OpSGreaterThanEqual: case OpUGreaterThanEqual: case OpFOrdGreaterThanEqual: case OpFUnordGreaterThanEqual: return ">=";
    default: return NULL;
    }
}

/* A comparison whose RESULT is a bool vector is component-wise in SPIR-V; the
 * GLSL operators reduce to one bool (or do not exist on vectors), so those map
 * onto the relational built-ins instead. */
static const char *vec_cmp_str(uint32_t op)
{
    switch (op) {
    case OpIEqual: case OpFOrdEqual: case OpFUnordEqual: return "equal";
    case OpINotEqual: case OpFOrdNotEqual: case OpFUnordNotEqual: return "notEqual";
    case OpSLessThan: case OpULessThan: case OpFOrdLessThan: case OpFUnordLessThan: return "lessThan";
    case OpSGreaterThan: case OpUGreaterThan: case OpFOrdGreaterThan: case OpFUnordGreaterThan: return "greaterThan";
    case OpSLessThanEqual: case OpULessThanEqual: case OpFOrdLessThanEqual: case OpFUnordLessThanEqual: return "lessThanEqual";
    case OpSGreaterThanEqual: case OpUGreaterThanEqual: case OpFOrdGreaterThanEqual: case OpFUnordGreaterThanEqual: return "greaterThanEqual";
    default: return NULL;
    }
}

static int is_mul_op(uint32_t op)
{
    return op == OpVectorTimesScalar || op == OpMatrixTimesScalar ||
           op == OpVectorTimesMatrix || op == OpMatrixTimesVector ||
           op == OpMatrixTimesMatrix;
}

/* GLSL.std.450 extended instruction -> GLSL call.  Returns 0 on success. */
static int emit_extinst(gctx *c, const spirv_insn *in, int ind)
{
    uint32_t setid = in->w[3], eop = in->w[4];
    const uint32_t *a = in->w + 5;
    uint32_t na = in->wc - 5;
    if (setid != c->m->glsl450_set) return decl(c, "non-GLSL.std.450 extended set");
    switch (eop) {
    case G_FAbs: case G_SAbs: case G_FSign: case G_SSign:
    case G_Floor: case G_Ceil: case G_Fract: case G_Sqrt: case G_InverseSqrt:
    case G_Round: case G_RoundEven:
    case G_Sin: case G_Cos: case G_Tan: case G_Asin: case G_Acos: case G_Atan:
    case G_Sinh: case G_Cosh: case G_Tanh: case G_Exp: case G_Exp2: case G_Log:
    case G_Log2: case G_Radians: case G_Degrees: case G_Normalize:
        if (na != 1) return decl(c, "bad extinst arity");
        if (assign_start(c, in, ind) != 0) return -1;
        {
            const char *fn;
            switch (eop) {
            case G_FAbs: case G_SAbs: fn = "abs"; break;
            case G_FSign: case G_SSign: fn = "sign"; break;
            case G_Floor: fn = "floor"; break;
            case G_Ceil: fn = "ceil"; break;
            /* GLSL.std.450 Round leaves the 0.5 tie direction to the
             * implementation -- exactly like GLSL's round(), which is what the
             * reference Shadertoy source calls.  roundEven() is the
             * half-to-even form. */
            case G_Round: fn = "round"; break;
            case G_RoundEven: fn = "roundEven"; break;
            case G_Fract: fn = "fract"; break;
            case G_Sqrt: fn = "sqrt"; break;
            case G_InverseSqrt: fn = "inversesqrt"; break;
            case G_Sin: fn = "sin"; break; case G_Cos: fn = "cos"; break;
            case G_Tan: fn = "tan"; break; case G_Asin: fn = "asin"; break;
            case G_Acos: fn = "acos"; break; case G_Atan: fn = "atan"; break;
            case G_Sinh: fn = "sinh"; break; case G_Cosh: fn = "cosh"; break;
            case G_Tanh: fn = "tanh"; break; case G_Exp: fn = "exp"; break;
            case G_Exp2: fn = "exp2"; break; case G_Log: fn = "log"; break;
            case G_Log2: fn = "log2"; break; case G_Radians: fn = "radians"; break;
            case G_Degrees: fn = "degrees"; break; default: fn = "normalize"; break;
            }
            gf(c, "%s(%s);\n", fn, idname(c, a[0]));
        }
        return 0;
    case G_Trunc:
        if (na != 1) return decl(c, "bad extinst arity");
        /* GLSL ES 3.10 has no trunc(); x - fract(x) is exact for finite x. */
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "(%s - fract(%s));\n", idname(c, a[0]), idname(c, a[0]));
        return 0;
    case G_Pow: case G_Atan2: case G_FMin: case G_NMin: case G_FMax: case G_NMax:
    case G_UMin: case G_SMin: case G_UMax: case G_SMax: case G_Distance:
    case G_Cross: case G_Reflect:
        if (na != 2) return decl(c, "bad extinst arity");
        if (assign_start(c, in, ind) != 0) return -1;
        {
            const char *fn;
            switch (eop) {
            case G_Pow: fn = "pow"; break; case G_Atan2: fn = "atan"; break;
            case G_FMin: case G_NMin: case G_UMin: case G_SMin: fn = "min"; break;
            case G_FMax: case G_NMax: case G_UMax: case G_SMax: fn = "max"; break;
            case G_Distance: fn = "distance"; break; case G_Cross: fn = "cross"; break;
            default: fn = "reflect"; break;
            }
            gf(c, "%s(%s, %s);\n", fn, idname(c, a[0]), idname(c, a[1]));
        }
        return 0;
    case G_FMix:
        if (na != 3) return decl(c, "bad extinst arity");
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "mix(%s, %s, %s);\n", idname(c, a[0]), idname(c, a[1]), idname(c, a[2]));
        return 0;
    case G_Fma:
        /* The on-device mesa frontend has no fma() builtin; expand to a*b+c,
         * which is what the CPU interpreter computes for GLSL.std.450 Fma and
         * which mesa folds into a V3D FFMA anyway (same single-rounding result). */
        if (na != 3) return decl(c, "bad extinst arity");
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "(%s * %s + %s);\n",
           idname(c, a[0]), idname(c, a[1]), idname(c, a[2]));
        return 0;
    case G_FClamp: case G_NClamp: case G_UClamp: case G_SClamp: case G_SmoothStep:
        if (na != 3) return decl(c, "bad extinst arity");
        if (assign_start(c, in, ind) != 0) return -1;
        {
            const char *fn = (eop == G_SmoothStep) ? "smoothstep" : "clamp";
            gf(c, "%s(%s, %s, %s);\n", fn, idname(c, a[0]), idname(c, a[1]), idname(c, a[2]));
        }
        return 0;
    case G_Step:
        if (na != 2) return decl(c, "bad extinst arity");
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "step(%s, %s);\n", idname(c, a[0]), idname(c, a[1]));
        return 0;
    case G_Length:
        if (na != 1) return decl(c, "bad extinst arity");
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "length(%s);\n", idname(c, a[0]));
        return 0;
    default:
        return decl(c, "unsupported GLSL.std.450 instruction");
    }
}

/* Build the component-path suffix (extract/insert share it).  SPIR-V composite
 * indices are literal words, not ids. */
static int build_member_path(gctx *c, uint32_t cur_tid, const uint32_t *idx,
                             uint32_t nidx, char *out, size_t n)
{
    uint32_t i;
    out[0] = '\0';
    for (i = 0; i < nidx; i++) {
        spirv_type *t = spirv_type_find(c->m, cur_tid);
        char piece[32];
        uint32_t k = idx[i];   /* literal index */
        if (!t) return decl(c, "composite: bad type");
        if (t->op == OpTypeStruct) {
            member_sel(c, cur_tid, k, piece, sizeof piece);
            cur_tid = struct_member_type(c, cur_tid, k);
        } else if (t->op == OpTypeVector) {
            if (k > 3) return decl(c, "vector index out of range");
            snprintf(piece, sizeof piece, ".%c", swz[k]);
            cur_tid = t->elem;
        } else if (t->op == OpTypeMatrix || t->op == OpTypeArray ||
                   t->op == OpTypeRuntimeArray) {
            snprintf(piece, sizeof piece, "[%u]", k);
            cur_tid = t->elem;
        } else {
            return decl(c, "composite into unsupported type");
        }
        if (strlen(out) + strlen(piece) + 1 >= n) return decl(c, "composite path too long");
        strcat(out, piece);
    }
    return 0;
}

/* ---- pointer parameters: `in` vs `inout` ----------------------------------
 * glslang declares EVERY non-entry function parameter as a Function-storage
 * OpTypePointer, so a by-value GLSL parameter such as `map(vec3 p, Grid g)`
 * arrives as a pointer.  Emitting all of them `inout` -- the only qualifier the
 * first implementation used -- is correct but ruinous on the GPU: GLSL then
 * copies the argument in AND back out on every call, and the call site has to
 * materialise a fresh lvalue for a value that is never written back.  In a
 * raymarcher, where map() runs once per march step, that marshalling is a
 * per-pixel tax; on vktuner 87 of 97 call-site arguments were read-only.
 *
 * `in` is safe exactly when the callee never writes through the pointer, so
 * this analysis only has to be COMPLETE about writes.  A Function-storage
 * pointer is written by OpStore / OpCopyMemory / an atomic, or by being
 * forwarded to another OpFunctionCall, directly or through a pointer derived by
 * OpAccessChain / OpInBoundsAccessChain / OpCopyObject / OpPhi / OpSelect /
 * OpBitcast.  Every other instruction can only read it. */
static int func_param_written(gctx *c, spirv_func *f, uint32_t pid)
{
    spirv_module *m = c->m;
    uint8_t *der;
    uint32_t pc;
    int written = 0;

    if (!f || f->first_block == 0xffffffffu) return 1;
    if (pid == 0u || pid >= m->bound) return 1;
    der = (uint8_t *)calloc(m->bound, 1);
    if (!der) return 1;                 /* cannot prove anything: stay inout */
    der[pid] = 1;

    for (pc = f->start; pc <= f->end && pc < m->ninsns && !written; pc++) {
        const spirv_insn *in = &m->insns[pc];
        const uint32_t *w = in->w;
        uint32_t k, n = in->wc;

        switch (in->op) {
        case OpAccessChain: case OpInBoundsAccessChain:
        case OpCopyObject: case OpBitcast:
            if (n > 3u && w[3] < m->bound && der[w[3]] && w[2] < m->bound)
                der[w[2]] = 1;
            break;
        case OpPhi: case OpSelect:
            for (k = 3; k < n; k++)
                if (w[k] < m->bound && der[w[k]]) {
                    if (w[2] < m->bound) der[w[2]] = 1;
                    break;
                }
            break;
        case OpStore: case OpCopyMemory:
            if (n > 1u && w[1] < m->bound && der[w[1]]) written = 1;
            break;
        case OpFunctionCall:
            for (k = 4; k < n; k++)
                if (w[k] < m->bound && der[w[k]]) { written = 1; break; }
            break;
        default:
            /* Atomics (227..242) write through their pointer operand.  Their
             * scope and semantics words are literals that may collide with an
             * id, so scan every word and err towards `inout`. */
            if (in->op >= 227u && in->op <= 242u)
                for (k = 1; k < n; k++)
                    if (w[k] < m->bound && der[w[k]]) { written = 1; break; }
            break;
        }
    }
    free(der);
    return written;
}

#define FP_MAX 32u

/* The callee's OpFunctionParameter result ids and type ids, in declaration
 * order (they sit between OpFunction and the first OpLabel). */
static uint32_t func_params(gctx *c, spirv_func *f, uint32_t *ids, uint32_t *tys)
{
    uint32_t pc, n = 0;
    for (pc = f->start + 1; pc < f->first_block && n < FP_MAX; pc++) {
        const spirv_insn *in = &c->m->insns[pc];
        if (in->op != OpFunctionParameter) continue;
        ids[n] = in->w[2];
        tys[n] = in->w[1];
        n++;
    }
    return n;
}

/* A read-only (`in`) pointer parameter needs no lvalue, so the call site can
 * pass the value that was stored into the argument variable and let that
 * variable's store die.  Only a single-assignment source qualifies: an
 * OpVariable / OpPhi / OpUndef / OpFunctionParameter id is declared and then
 * reassigned in GLSL, so reading one at the call could observe a later value
 * than the one that was stored.  The store must also be in the SAME basic block
 * as the call, otherwise SPIR-V block order says nothing about which of the two
 * runs last. */
static uint32_t call_arg_value(gctx *c, uint32_t argid, uint32_t call_index)
{
    spirv_module *m = c->m;
    uint32_t pc;

    if (argid == 0u || argid >= m->bound || !c->f) return 0;
    if (call_index <= c->f->start) return 0;

    for (pc = call_index; pc-- > c->f->start; ) {
        const spirv_insn *in = &m->insns[pc];
        uint32_t v;
        int32_t d;

        if (in->op == OpLabel) return 0;      /* left the block: order unknown */
        if (in->op != OpStore || in->wc < 3u || in->w[1] != argid) continue;

        v = in->w[2];
        if (v == 0u || v >= m->bound) return 0;
        d = m->def_at ? m->def_at[v] : -1;
        if (d < 0) return 0;
        switch (m->insns[d].op) {
        case OpVariable: case OpPhi: case OpUndef: case OpFunctionParameter:
            return 0;
        default:
            return v;
        }
    }
    return 0;
}

static int emit_stmt(gctx *c, const spirv_insn *in, int ind)
{
    const uint32_t *w = in->w;
    char tn[32];

    switch (in->op) {
    case OpNop: case OpLine: case OpLoopMerge: case OpSelectionMerge:
        return 0;

    case OpUndef:
        if (type_name(c, w[1], tn, sizeof tn) != 0) return -1;
        indent(c, ind); gf(c, "%s v%u;\n", tn, w[2]);
        return 0;

    case OpVariable: {
        uint32_t storage = (in->wc >= 4) ? w[3] : 0;
        spirv_type *pt;
        if (c->var_dead && w[2] < c->m->bound && c->var_dead[w[2]]) return 0;
        pt = spirv_type_find(c->m, w[1]);
        uint32_t pointee = pt ? pt->elem : 0;
        spirv_type *pdt = spirv_type_find(c->m, pointee);
        char nm[32];
        if (storage != SC_Function)
            return decl(c, "non-function variable inside a body");
        if (type_name(c, pointee, tn, sizeof tn) != 0) return -1;
        snprintf(nm, sizeof nm, "v%u", w[2]);
        set_name(c, w[2], nm);
        c->is_ptr[w[2]] = 1;
        indent(c, ind);
        if (pdt && pdt->op == OpTypeArray) {
            /* GLSL array declarator syntax; no array constructors exist, so an
             * initializer must be a whole-array store lowered per element. */
            spirv_type *ae = spirv_type_find(c->m, pdt->elem);
            char en[32];
            if (!ae || type_name(c, pdt->elem, en, sizeof en) != 0) return -1;
            gf(c, "%s %s[%u];\n", en, nm, pdt->count);
            if (in->wc >= 5) return emit_array_store(c, w[2], w[4], ind);
            return 0;
        }
        if (in->wc >= 5) gf(c, "%s %s = %s;\n", tn, nm, idname(c, w[4]));
        else gf(c, "%s %s;\n", tn, nm);
        return 0;
    }

    case OpAccessChain: case OpInBoundsAccessChain: {
        spirv_type *bt = spirv_type_find(c->m, id_type(c, w[3]));
        uint32_t pointee = bt ? bt->elem : 0;
        uint32_t nidx = in->wc - 4;
        char *lv;
        /* A flattened UBO/push block: the first index selects one of the emitted
         * member uniforms (a direct identifier); any remaining indices index into
         * that member's value (a vector component / matrix column). */
        if (c->flat_var && w[3] < c->m->bound && c->flat_var[w[3]] && nidx >= 1) {
            int32_t d0 = (w[4] < c->m->bound) ? c->m->def_at[w[4]] : -1;
            const spirv_glsl_flat *fl = NULL;
            uint32_t mk, fi;
            if (d0 < 0 || c->m->insns[d0].op != OpConstant)
                return decl(c, "non-constant UBO/push member index");
            mk = c->m->insns[d0].w[3];
            for (fi = 0; fi < (uint32_t)c->nflat; fi++)
                if (c->flat[fi].var == w[3] && c->flat[fi].member == mk)
                    { fl = &c->flat[fi]; break; }
            if (!fl) return decl(c, "UBO/push member not flattened");
            if (nidx == 1)
                lv = strdup(fl->name);
            else
                lv = build_access_chain(c, fl->name,
                                        struct_member_type(c, pointee, mk),
                                        w + 5, nidx - 1);
        } else {
            lv = build_access_chain(c, idname(c, w[3]), pointee, w + 4, nidx);
        }
        if (!lv) return -1;
        set_name(c, w[2], lv);
        free(lv);
        c->is_ptr[w[2]] = 1;
        return 0;
    }

    case OpLoad: {
        spirv_type *rt = spirv_type_find(c->m, w[1]);
        /* loading a sampler/image just aliases the uniform name */
        if (rt && (rt->op == OpTypeSampledImage || rt->op == OpTypeImage ||
                   rt->op == OpTypeSampler)) {
            set_name(c, w[2], idname(c, w[3]));
            return 0;
        }
        /* whole-array load: alias the source lvalue.  GLSL cannot copy arrays;
         * this is exact for the write-once-then-index pattern (the array is
         * fully stored before any whole load and never written afterwards). */
        if (rt && rt->op == OpTypeArray) {
            set_name(c, w[2], idname(c, w[3]));
            return 0;
        }
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "%s;\n", idname(c, w[3]));
        return 0;
    }

    case OpStore: {
        spirv_type *pt;
        if (c->var_dead && w[1] < c->m->bound && c->var_dead[w[1]]) return 0;
        pt = spirv_type_find(c->m, id_type(c, w[1]));
        spirv_type *pdt = pt ? spirv_type_find(c->m, pt->elem) : NULL;
        if (pdt && pdt->op == OpTypeArray)
            return emit_array_store(c, w[1], w[2], ind);
        indent(c, ind);
        gf(c, "%s = %s;\n", idname(c, w[1]), idname(c, w[2]));
        return 0;
    }

    case OpArrayLength: {
        /* base ptr w[3], member index w[4]; runtime array named "data" */
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "uint(%s.data.length());\n", idname(c, w[3]));
        return 0;
    }

    case OpCopyObject:
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "%s;\n", idname(c, w[3]));
        return 0;

    case OpSelect: {
        /* scalar-bool condition maps onto the GLSL ternary (vector results
         * are fine); a per-component bool vector maps onto mix(x,y,bvec),
         * which selects y where true -- note the swapped operand order. */
        spirv_type *ct = spirv_type_find(c->m, id_type(c, w[3]));
        spirv_type *ce = (ct && ct->op == OpTypeVector)
                         ? spirv_type_find(c->m, ct->elem) : NULL;
        if (!ct || (ct->op != OpTypeBool &&
                    !(ce && ce->op == OpTypeBool)))
            return decl(c, "vector select unsupported");
        /* GLSL's ternary operator cannot select between two structs */
        {
            spirv_type *rt = spirv_type_find(c->m, w[1]);
            if (rt && rt->op == OpTypeStruct)
                return decl(c, "struct select unsupported");
        }
        if (assign_start(c, in, ind) != 0) return -1;
        if (ct->op == OpTypeBool)
            gf(c, "(%s ? %s : %s);\n", idname(c, w[3]), idname(c, w[4]), idname(c, w[5]));
        else
            gf(c, "mix(%s, %s, %s);\n", idname(c, w[5]), idname(c, w[4]), idname(c, w[3]));
        return 0;
    }

    case OpSNegate: case OpFNegate:
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "(-%s);\n", idname(c, w[3]));
        return 0;
    case OpNot:
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "(~%s);\n", idname(c, w[3]));
        return 0;
    case OpLogicalNot:
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "(!%s);\n", idname(c, w[3]));
        return 0;
    case OpAny: case OpAll:
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "%s(%s);\n", in->op == OpAny ? "any" : "all", idname(c, w[3]));
        return 0;

    case OpDot:
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "dot(%s, %s);\n", idname(c, w[3]), idname(c, w[4]));
        return 0;
    case OpTranspose:
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "transpose(%s);\n", idname(c, w[3]));
        return 0;
    case OpOuterProduct:
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "outerProduct(%s, %s);\n", idname(c, w[3]), idname(c, w[4]));
        return 0;

    case OpConvertFToS: case OpConvertFToU: case OpConvertSToF: case OpConvertUToF:
    case OpUConvert: case OpSConvert: case OpFConvert:
        if (assign_start(c, in, ind) != 0) return -1;
        {
            char rn[32];
            if (type_name(c, w[1], rn, sizeof rn) != 0) return -1;
            gf(c, "%s(%s);\n", rn, idname(c, w[3]));
        }
        return 0;

    case OpBitcast: {
        spirv_type *st = spirv_type_find(c->m, id_type(c, w[3]));
        spirv_type *dt = spirv_type_find(c->m, w[1]);
        spirv_type *se, *de;
        int sf, df;
        if (!st || !dt) return decl(c, "bitcast: bad type");
        se = (st->op == OpTypeVector) ? spirv_type_find(c->m, st->elem) : st;
        de = (dt->op == OpTypeVector) ? spirv_type_find(c->m, dt->elem) : dt;
        if (!se || !de) return decl(c, "bitcast: bad element");
        sf = (se->op == OpTypeFloat);
        df = (de->op == OpTypeFloat);
        if (sf == df) {
            /* float<->float or int<->uint: same-width reinterpret */
            if (sf) { if (assign_start(c, in, ind) != 0) return -1; gf(c, "%s;\n", idname(c, w[3])); return 0; }
            return decl(c, "int/uint bitcast unsupported");
        }
        if (assign_start(c, in, ind) != 0) return -1;
        if (sf) gf(c, "%s(%s);\n", de->is_signed ? "floatBitsToInt" : "floatBitsToUint", idname(c, w[3]));
        else    gf(c, "%s(%s);\n", se->is_signed ? "intBitsToFloat" : "uintBitsToFloat", idname(c, w[3]));
        return 0;
    }

    case OpCompositeConstruct:
        if (assign_start(c, in, ind) != 0) return -1;
        {
            char rn[32];
            uint32_t k;
            if (type_name(c, w[1], rn, sizeof rn) != 0) return -1;
            gf(c, "%s(", rn);
            for (k = 3; k < in->wc; k++)
                gf(c, "%s%s", (k > 3) ? ", " : "", idname(c, w[k]));
            gf(c, ");\n");
        }
        return 0;

    case OpCompositeExtract: {
        char path[128];
        uint32_t bt = id_type(c, w[3]);
        if (build_member_path(c, bt, w + 4, in->wc - 4, path, sizeof path) != 0) return -1;
        if (assign_start(c, in, ind) != 0) return -1;
        gf(c, "%s%s;\n", idname(c, w[3]), path);
        return 0;
    }

    case OpCompositeInsert: {
        char path[128];
        uint32_t bt = id_type(c, w[4]);
        if (build_member_path(c, bt, w + 5, in->wc - 5, path, sizeof path) != 0) return -1;
        if (type_name(c, w[1], tn, sizeof tn) != 0) return -1;
        indent(c, ind); gf(c, "%s v%u = %s;\n", tn, w[2], idname(c, w[4]));
        indent(c, ind); gf(c, "v%u%s = %s;\n", w[2], path, idname(c, w[3]));
        return 0;
    }

    case OpVectorShuffle: {
        spirv_type *v1 = spirv_type_find(c->m, id_type(c, w[3]));
        uint32_t n0 = v1 ? v1->comps : 0, k;
        if (!v1 || v1->op != OpTypeVector) return decl(c, "shuffle of a non-vector");
        if (assign_start(c, in, ind) != 0) return -1;
        {
            char rn[32];
            if (type_name(c, w[1], rn, sizeof rn) != 0) return -1;
            gf(c, "%s(", rn);
        }
        for (k = 5; k < in->wc; k++) {
            uint32_t comp = w[k];
            gf(c, "%s%s.%c", (k > 5) ? ", " : "",
               (comp < n0) ? idname(c, w[3]) : idname(c, w[4]),
               swz[(comp < n0) ? comp : comp - n0]);
        }
        gf(c, ");\n");
        return 0;
    }

    case OpImageSampleImplicitLod:
        if (assign_start(c, in, ind) != 0) return -1;
        if (c->soft_tex) {
            /* map the sampled image back to its sampler unit: the OpLoad alias
             * keeps the "v<varid>" name declared for the sampler variable. */
            const char *sn = idname(c, w[3]);
            int q, unit = -1;
            for (q = 0; q < c->nsampler; q++) {
                char vn[32];
                snprintf(vn, sizeof vn, "v%u", c->sampler_var[q]);
                if (strcmp(sn, vn) == 0) { unit = q; break; }
            }
            if (unit < 0) return decl(c, "image sample of an unknown sampler");
            gf(c, "vkSoftSample%d(%s);\n", unit, idname(c, w[4]));
            return 0;
        }
        gf(c, "texture(%s, %s);\n", idname(c, w[3]), idname(c, w[4]));
        return 0;

    case OpExtInst:
        return emit_extinst(c, in, ind);

    case OpFunctionCall: {
        /* w[3] = callee id, w[4..] = arguments.  A pointer argument whose callee
         * parameter is read-only passes the stored VALUE (no lvalue, hence no
         * copy-in/copy-out); anything else passes the caller's lvalue so a
         * write-back lands in the caller's variable.  A void return is a bare
         * statement (its result id is never used). */
        spirv_func *cf = spirv_func_find(c->m, w[3]);
        spirv_type *rt = spirv_type_find(c->m, w[1]);
        uint32_t pid[FP_MAX], pty[FP_MAX];
        uint32_t np;
        uint32_t k;
        if (!cf || cf->first_block == 0xffffffffu)
            return decl(c, "call to an unknown function");
        if (rt && rt->op == OpTypeVoid) {
            indent(c, ind);
        } else {
            if (assign_start(c, in, ind) != 0) return -1;
        }
        np = func_params(c, cf, pid, pty);
        gf(c, "f%u(", w[3]);
        for (k = 4; k < in->wc; k++) {
            uint32_t a = w[k];
            const char *nm = idname(c, a);
            uint32_t j = k - 4;
            if (j < np && a < c->m->bound) {
                spirv_type *pt = spirv_type_find(c->m, pty[j]);
                if (pt && pt->op == OpTypePointer && pt->storage == SC_Function &&
                    !func_param_written(c, cf, pid[j])) {
                    uint32_t v = call_arg_value(c, a, in->index);
                    if (v) nm = idname(c, v);
                }
            }
            gf(c, "%s%s", (k > 4) ? ", " : "", nm);
        }
        gf(c, ");\n");
        return 0;
    }

    default: {
        const char *bo = binop_str(in->op);
        if (bo) {
            spirv_type *rt = spirv_type_find(c->m, w[1]);
            const char *vc = (rt && rt->op == OpTypeVector) ? vec_cmp_str(in->op) : NULL;
            if (in->wc < 5) return decl(c, "bad binary op");
            if (assign_start(c, in, ind) != 0) return -1;
            if (vc) gf(c, "%s(%s, %s);\n", vc, idname(c, w[3]), idname(c, w[4]));
            else gf(c, "(%s %s %s);\n", idname(c, w[3]), bo, idname(c, w[4]));
            return 0;
        }
        if (is_mul_op(in->op)) {
            if (assign_start(c, in, ind) != 0) return -1;
            gf(c, "(%s * %s);\n", idname(c, w[3]), idname(c, w[4]));
            return 0;
        }
        if (in->op == OpFMod) {
            if (assign_start(c, in, ind) != 0) return -1;
            gf(c, "mod(%s, %s);\n", idname(c, w[3]), idname(c, w[4]));
            return 0;
        }
        {
            char msg[64];
            snprintf(msg, sizeof msg, "unsupported opcode %u", in->op);
            return decl(c, msg);
        }
    }
    }
}

/* ---- structured control flow --------------------------------------------- */
typedef struct {
    uint32_t label;
    int32_t  start;
    int32_t  term;
    uint32_t merge, cont;
    int      is_loop, is_sel;
} blockinfo;

static int get_block(gctx *c, uint32_t label, blockinfo *bi)
{
    int32_t li, pc;
    if (label >= c->m->bound) return decl(c, "bad label");
    li = c->m->label_at[label];
    if (li < 0 || c->m->insns[li].op != OpLabel) return decl(c, "label is not a block");
    memset(bi, 0, sizeof(*bi));
    bi->label = label;
    bi->start = li;
    for (pc = li + 1; pc < (int32_t)c->m->ninsns; pc++) {
        spirv_insn *in = &c->m->insns[pc];
        switch (in->op) {
        case OpLoopMerge:
            bi->is_loop = 1; bi->merge = in->w[1]; bi->cont = in->w[2];
            break;
        case OpSelectionMerge:
            bi->is_sel = 1; bi->merge = in->w[1];
            break;
        case OpBranch: case OpBranchConditional: case OpReturn: case OpReturnValue:
        case OpKill: case OpUnreachable: case OpSwitch: case OpTerminateInvocation:
            bi->term = pc;
            return 0;
        default:
            break;
        }
    }
    return decl(c, "block without a terminator");
}

/* Instructions that may legally precede the OpPhi run at the head of a block
 * (merge/line markers).  The phi scan skips these and stops at anything else. */
static int phi_prelude_op(uint32_t op)
{
    return op == OpLoopMerge || op == OpSelectionMerge ||
           op == OpLine || op == OpNop;
}

/* Emit phi copies flowing along the single-successor edge from -> to. */
static void emit_phi_copies(gctx *c, uint32_t to, uint32_t from, int ind)
{
    int32_t li, pc;
    if (to >= c->m->bound) return;
    li = c->m->label_at[to];
    if (li < 0) return;
    for (pc = li + 1; pc < (int32_t)c->m->ninsns; pc++) {
        spirv_insn *in = &c->m->insns[pc];
        uint32_t k;
        if (in->op != OpPhi) {
            if (phi_prelude_op(in->op)) continue;
            break;
        }
        if (c->phi_dead && in->w[2] < c->m->bound && c->phi_dead[in->w[2]]) continue;
        for (k = 3; k + 1 < in->wc; k += 2) {
            if (in->w[k + 1] == from) {
                indent(c, ind);
                gf(c, "v%u = %s;\n", in->w[2], idname(c, in->w[k]));
                break;
            }
        }
    }
}

static int phi_uses_edge(gctx *c, uint32_t to, uint32_t from)
{
    int32_t li, pc;
    if (to >= c->m->bound) return 0;
    li = c->m->label_at[to];
    if (li < 0) return 0;
    for (pc = li + 1; pc < (int32_t)c->m->ninsns; pc++) {
        spirv_insn *in = &c->m->insns[pc];
        uint32_t k;
        if (in->op != OpPhi) {
            if (phi_prelude_op(in->op)) continue;
            break;
        }
        if (c->phi_dead && in->w[2] < c->m->bound && c->phi_dead[in->w[2]]) continue;
        for (k = 3; k + 1 < in->wc; k += 2)
            if (in->w[k + 1] == from) return 1;
    }
    return 0;
}

static int is_barrier(gctx *c, uint32_t label)
{
    int i;
    for (i = 0; i < c->nbar; i++) if (c->barriers[i] == label) return 1;
    return 0;
}

/* Conservative dead-phi elimination.  The SSA lowering declares every OpPhi
 * result as a function-scope mutable local and emits a copy along each incoming
 * edge.  glslang leaves some phi results entirely unused (a raymarcher's rp/rd/
 * grid merge copies, e.g.); ir3's NIR DCE does NOT remove these dead loop-carried
 * stores, so each survives as a register write every iteration and bloats the
 * kernel versus the structured GLSL the GL path feeds the same compiler.  A phi
 * whose result id is referenced nowhere but its own definition is dead: drop its
 * declaration and edge copies (ir3 then DCEs the upstream copies that fed it).
 * Counting every operand word only over-counts uses, so a live phi is never
 * dropped.  NULL phi_dead (plain spirv_to_glsl path) leaves emission unchanged. */
static void mark_dead_phis(gctx *c)
{
    spirv_module *m = c->m;
    uint32_t bound = m->bound ? m->bound : 1;
    uint8_t  *is_phi = (uint8_t *)calloc(bound, 1);
    uint32_t *cnt = (uint32_t *)calloc(bound, sizeof(uint32_t));
    uint32_t i, p;
    if (!c->phi_dead || !is_phi || !cnt) { free(is_phi); free(cnt); return; }
    for (i = 0; i < m->ninsns; i++) {
        const spirv_insn *in = &m->insns[i];
        if (in->op == OpPhi && in->wc >= 3 && in->w[2] < bound)
            is_phi[in->w[2]] = 1;
    }
    for (i = 0; i < m->ninsns; i++) {
        const spirv_insn *in = &m->insns[i];
        for (p = 1; p < in->wc; p++) {
            uint32_t id = in->w[p];
            if (id < bound && is_phi[id]) cnt[id]++;
        }
    }
    for (i = 0; i < m->ninsns; i++) {
        const spirv_insn *in = &m->insns[i];
        if (in->op == OpPhi && in->wc >= 3 && in->w[2] < bound)
            c->phi_dead[in->w[2]] = (cnt[in->w[2]] <= 1u) ? 1u : 0u;
    }
    free(is_phi);
    free(cnt);
}

/* Dead function-storage variable elimination.  glslang lowers a shader's mutable
 * locals (a raymarcher's rp/rd/grid/isect) to OpVariable + OpLoad/OpStore rather
 * than SSA phis.  The transpiler's read-only call-argument forwarding
 * (call_arg_value) passes the stored VALUE to a callee instead of the variable
 * lvalue, so a variable whose only uses are such forwarded call args is never
 * read in the emitted GLSL -- yet its declaration and every OpStore survive as
 * dead register writes each loop iteration, which ir3's NIR DCE does not remove.
 * Drop the declaration and the direct stores; ir3 then DCEs the loads that fed
 * them.  A variable is kept alive if ANY instruction reads it: an OpLoad / access
 * chain / copy / image op, or a call arg that is NOT forwarded (inout param, or
 * call_arg_value finds no same-block store).  Debug names live in the module
 * preamble, outside the per-function scan, so they never count as a use. */
static int var_ref_is_read(gctx *c, const spirv_insn *u, uint32_t vid)
{
    uint32_t k;
    switch (u->op) {
    case OpVariable: case OpStore: case OpNop: case OpLine:
    case OpLabel: case OpLoopMerge: case OpSelectionMerge:
    case OpBranch: case OpBranchConditional: case OpSwitch:
    case OpFunction: case OpFunctionEnd: case OpFunctionParameter:
        return 0;   /* declaration / write / control flow: not a value read */
    case OpFunctionCall: {
        spirv_func *cf = spirv_func_find(c->m, u->w[3]);
        uint32_t pid[FP_MAX], pty[FP_MAX], np, j;
        if (!cf || cf->first_block == 0xffffffffu) return 1;
        np = func_params(c, cf, pid, pty);
        for (k = 4; k < u->wc; k++) {
            if (u->w[k] != vid) continue;
            j = k - 4;
            if (j < np) {
                spirv_type *pt = spirv_type_find(c->m, pty[j]);
                if (pt && pt->op == OpTypePointer && pt->storage == SC_Function &&
                    !func_param_written(c, cf, pid[j])) {
                    if (!call_arg_value(c, vid, u->index)) return 1; /* lvalue */
                    continue;   /* forwarded: the variable itself is not read */
                }
            }
            return 1;
        }
        return 0;
    }
    default:
        for (k = 1; k < u->wc; k++)
            if (u->w[k] == vid) return 1;
        return 0;
    }
}

static void mark_dead_vars(gctx *c)
{
    spirv_module *m = c->m;
    spirv_func *save_f = c->f;
    uint32_t fi, pc, pc2;
    if (!c->var_dead) return;
    for (fi = 0; fi < m->nfuncs; fi++) {
        spirv_func *f = &m->funcs[fi];
        if (f->first_block == 0xffffffffu) continue;
        c->f = f;
        for (pc = f->start; pc <= f->end && pc < m->ninsns; pc++) {
            const spirv_insn *in = &m->insns[pc];
            uint32_t vid;
            int read = 0;
            if (in->op != OpVariable || in->wc < 4 || in->w[3] != SC_Function)
                continue;
            vid = in->w[2];
            if (vid >= m->bound) continue;
            for (pc2 = f->start; pc2 <= f->end && pc2 < m->ninsns && !read; pc2++)
                read = var_ref_is_read(c, &m->insns[pc2], vid);
            if (!read) c->var_dead[vid] = 1;
        }
    }
    c->f = save_f;
}

static void emit_region(gctx *c, uint32_t label, uint32_t follow, int ind);

static void emit_body(gctx *c, const blockinfo *bi, int ind)
{
    int32_t pc;
    for (pc = bi->start + 1; pc < bi->term && !c->declined; pc++) {
        spirv_insn *in = &c->m->insns[pc];
        if (in->op == OpPhi || in->op == OpLabel || in->op == OpFunctionEnd) continue;
        if (emit_stmt(c, in, ind) != 0) return;
    }
}

static void emit_loop(gctx *c, const blockinfo *bi, uint32_t follow, int ind)
{
    spirv_insn *term = &c->m->insns[bi->term];
    uint32_t body_entry;
    indent(c, ind); gf(c, "for (;;) {\n");
    emit_body(c, bi, ind + 1);
    if (c->declined) return;
    if (term->op == OpBranchConditional) {
        uint32_t t = term->w[2], f = term->w[3];
        if (t == bi->merge) {
            indent(c, ind + 1); gf(c, "if (%s) break;\n", idname(c, term->w[1]));
            body_entry = f;
        } else if (f == bi->merge) {
            indent(c, ind + 1); gf(c, "if (!(%s)) break;\n", idname(c, term->w[1]));
            body_entry = t;
        } else {
            decl(c, "loop exit not through the merge block"); return;
        }
    } else if (term->op == OpBranch) {
        uint32_t t = term->w[1];
        if (t == bi->merge) {
            indent(c, ind + 1); gf(c, "break;\n");
            body_entry = 0;
        } else {
            /* glslang may split the loop: the header (LoopMerge) branches
             * unconditionally to a plain condition block whose conditional
             * branch selects body vs merge.  Fold that block into the loop
             * head here; it carries no merge instruction of its own. */
            blockinfo cb;
            if (get_block(c, t, &cb) == 0 && !cb.is_loop && !cb.is_sel &&
                c->m->insns[cb.term].op == OpBranchConditional) {
                spirv_insn *ct = &c->m->insns[cb.term];
                uint32_t ct_t = ct->w[2], ct_f = ct->w[3];
                emit_body(c, &cb, ind + 1);
                if (c->declined) return;
                if (ct_t == bi->merge) {
                    indent(c, ind + 1); gf(c, "if (%s) break;\n", idname(c, ct->w[1]));
                    body_entry = ct_f;
                } else if (ct_f == bi->merge) {
                    indent(c, ind + 1); gf(c, "if (!(%s)) break;\n", idname(c, ct->w[1]));
                    body_entry = ct_t;
                } else {
                    decl(c, "loop exit not through the merge block"); return;
                }
            } else {
                body_entry = t;
            }
        }
    } else {
        decl(c, "loop header without a branch"); return;
    }
    if (c->nbar + 2 > MAX_BARRIERS) { decl(c, "control flow too deep"); return; }
    c->barriers[c->nbar++] = bi->merge;
    c->barriers[c->nbar++] = bi->cont;
    c->loop_merge[c->nloop] = bi->merge;
    c->loop_cont[c->nloop] = bi->cont;
    c->nloop++;
    if (body_entry) emit_region(c, body_entry, bi->cont, ind + 1);
    c->nbar--;   /* pop cont so the continue block itself can be entered */
    emit_region(c, bi->cont, bi->label, ind + 1);
    c->nbar--;   /* pop merge */
    c->nloop--;
    indent(c, ind); gf(c, "}\n");
    emit_region(c, bi->merge, follow, ind);
}

static void emit_region(gctx *c, uint32_t label, uint32_t follow, int ind)
{
    blockinfo bi;
    spirv_insn *term;

    if (c->declined) return;
    if (label == 0 || label == follow) return;
    if (++c->depth > MAX_REGION_DEPTH) { c->depth--; decl(c, "control flow too deep"); return; }
    if (is_barrier(c, label)) { c->depth--; decl(c, "irregular control flow (break/continue escape)"); return; }

    if (get_block(c, label, &bi) != 0) { c->depth--; return; }

    if (bi.is_loop) {
        emit_loop(c, &bi, follow, ind);
        c->depth--;
        return;
    }

    emit_body(c, &bi, ind);
    term = &c->m->insns[bi.term];
    switch (term->op) {
    case OpReturn:
        indent(c, ind); gf(c, "return;\n");
        break;
    case OpUnreachable:
        break;
    case OpKill: case OpTerminateInvocation:
        if (c->mode == GM_RASTER) {
            /* the FS body runs inside vk_fs(); discard becomes "flag + return"
             * so the harness skips this pixel but keeps sweeping the tile. */
            indent(c, ind); gf(c, "vkKilled = true; return;\n");
            break;
        }
        if (c->ep->exec_model != SPIRV_EXEC_FRAGMENT) { decl(c, "discard outside a fragment shader"); break; }
        indent(c, ind); gf(c, "discard;\n");
        break;
    case OpReturnValue:
        if (c->in_func) {
            indent(c, ind); gf(c, "return %s;\n", idname(c, term->w[1]));
            break;
        }
        decl(c, "return with a value in an entry point");
        break;
    case OpSwitch:
        decl(c, "switch statements unsupported");
        break;
    case OpBranch: {
        uint32_t t = term->w[1];
        /* A branch onto the innermost enclosing loop's merge/continue block
         * is a structured break/continue (glslang emits these for `break`
         * and `continue` inside the loop body). */
        if (c->nloop > 0 && t == c->loop_merge[c->nloop - 1]) {
            indent(c, ind); gf(c, "break;\n");
            break;
        }
        if (c->nloop > 0 && t == c->loop_cont[c->nloop - 1] && t != follow) {
            /* A MID-BODY continue (the branch jumps to the continue construct
             * from inside the body, not as the body's natural fall-through).
             * The loop is emitted as for(;;) with the continue construct
             * (back-edge phi copies + loop increment) as straight-line code at
             * the body tail, NOT in a for-iteration clause, so a bare
             * `continue` would skip the increment and spin forever.  Run the
             * construct inline here, then loop.  The natural fall-through
             * (t == follow) is left to the default path below: it stops at the
             * construct, which emit_loop then emits once at the body tail. */
            blockinfo cb;
            emit_phi_copies(c, t, label, ind);
            if (get_block(c, t, &cb) == 0) {
                spirv_insn *ct;
                emit_body(c, &cb, ind);
                ct = &c->m->insns[cb.term];
                if (ct->op == OpBranch)
                    emit_phi_copies(c, ct->w[1], t, ind);
            }
            indent(c, ind); gf(c, "continue;\n");
            break;
        }
        emit_phi_copies(c, t, label, ind);
        if (t != follow) emit_region(c, t, follow, ind);
        break;
    }
    case OpBranchConditional: {
        uint32_t cond = term->w[1], t = term->w[2], f = term->w[3];
        int crit_t, crit_f;
        if (!bi.is_sel) { decl(c, "unstructured conditional branch"); break; }
        /* A critical edge (this branch is not the target's only predecessor)
         * cannot carry its phi copies at the branch tail.  When the target is
         * the merge block itself, the copies can instead be emitted INSIDE the
         * taking arm, which executes exactly on that edge. */
        crit_t = phi_uses_edge(c, t, label);
        crit_f = phi_uses_edge(c, f, label);
        if ((crit_t && t != bi.merge) || (crit_f && f != bi.merge)) {
            decl(c, "phi on a critical edge"); break;
        }
        if (c->nbar + 1 > MAX_BARRIERS) { decl(c, "control flow too deep"); break; }
        c->barriers[c->nbar++] = bi.merge;
        if (t == bi.merge && f == bi.merge) {
            /* both edges go straight to the merge: the phi copies (if any)
             * run unconditionally on either edge */
            if (crit_t) emit_phi_copies(c, t, label, ind);
        } else if (t == bi.merge) {
            /* the true edge skips straight to the merge: its phi copies go
             * in the else arm, which runs exactly on that edge */
            indent(c, ind); gf(c, "if (!(%s)) {\n", idname(c, cond));
            emit_region(c, f, bi.merge, ind + 1);
            if (crit_t) {
                indent(c, ind); gf(c, "} else {\n");
                emit_phi_copies(c, t, label, ind + 1);
            }
            indent(c, ind); gf(c, "}\n");
        } else if (f == bi.merge) {
            indent(c, ind); gf(c, "if (%s) {\n", idname(c, cond));
            emit_region(c, t, bi.merge, ind + 1);
            if (crit_f) {
                indent(c, ind); gf(c, "} else {\n");
                emit_phi_copies(c, f, label, ind + 1);
            }
            indent(c, ind); gf(c, "}\n");
        } else {
            indent(c, ind); gf(c, "if (%s) {\n", idname(c, cond));
            emit_region(c, t, bi.merge, ind + 1);
            indent(c, ind); gf(c, "} else {\n");
            emit_region(c, f, bi.merge, ind + 1);
            indent(c, ind); gf(c, "}\n");
        }
        c->nbar--;
        emit_region(c, bi.merge, follow, ind);
        break;
    }
    default:
        decl(c, "unsupported terminator");
        break;
    }
    c->depth--;
}

/* Declare every OpPhi result in the entry as a mutable local at the top. */
static void declare_phis(gctx *c, int ind)
{
    int32_t pc;
    for (pc = c->f->first_block; pc <= (int32_t)c->f->end; pc++) {
        spirv_insn *in = &c->m->insns[pc];
        char tn[32];
        if (in->op != OpPhi) continue;
        if (c->phi_dead && in->w[2] < c->m->bound && c->phi_dead[in->w[2]]) continue;
        if (type_name(c, in->w[1], tn, sizeof tn) != 0) return;
        indent(c, ind); gf(c, "%s v%u;\n", tn, in->w[2]);
    }
}

/* Emit the module's non-entry functions (the helpers an entry calls via
 * OpFunctionCall, e.g. a Shadertoy FS's string builders).  Prototypes go out
 * first so call order in the module does not matter, then each body with the
 * same SSA-lowering as the entry.  glslang passes aggregates and `out`
 * parameters (Shadertoy's mainImage fragColor) as Function-storage pointers:
 * they become GLSL `inout` value parameters, and the call site passes the
 * caller's lvalue so write-back lands in the caller's variable.  Any other
 * pointer parameter declines. */
static int func_param_is_ptr(gctx *c, uint32_t tid, uint32_t *pointee)
{
    spirv_type *t = spirv_type_find(c->m, tid);
    if (t && t->op == OpTypePointer && t->storage == SC_Function) {
        *pointee = t->elem;
        return 1;
    }
    *pointee = tid;
    return 0;
}

static int emit_functions(gctx *c)
{
    spirv_module *m = c->m;
    spirv_func *save_f = c->f;
    uint32_t fi, pass;

    for (pass = 0; pass < 2 && !c->declined; pass++) {
        for (fi = 0; fi < m->nfuncs && !c->declined; fi++) {
            spirv_func *f = &m->funcs[fi];
            spirv_insn *fin;
            char rt[32];
            uint32_t pc;
            const char *sep;
            if (f->id == c->ep->id || f->first_block == 0xffffffffu) continue;
            fin = &m->insns[f->start];
            if (fin->op != OpFunction) return decl(c, "bad function definition");
            if (type_name(c, f->ret_type, rt, sizeof rt) != 0) return -1;
            if (pass == 0) {
                /* prototype */
                gf(c, "%s f%u(", rt, f->id);
                sep = "";
                for (pc = f->start + 1; pc < f->first_block; pc++) {
                    spirv_insn *pin = &m->insns[pc];
                    char pt[32];
                    uint32_t pe;
                    int is_ptr;
                    if (pin->op != OpFunctionParameter) continue;
                    is_ptr = func_param_is_ptr(c, pin->w[1], &pe);
                    if (type_name(c, pe, pt, sizeof pt) != 0) return -1;
                    gf(c, "%s%s%s v%u", sep,
                       is_ptr ? (func_param_written(c, f, pin->w[2]) ? "inout " : "in ")
                              : "",
                       pt, pin->w[2]);
                    sep = ", ";
                }
                gf(c, ");\n");
                continue;
            }
            /* body */
            gf(c, "%s f%u(", rt, f->id);
            sep = "";
            for (pc = f->start + 1; pc < f->first_block; pc++) {
                spirv_insn *pin = &m->insns[pc];
                char pt[32], pn[24];
                uint32_t pe;
                int is_ptr;
                if (pin->op != OpFunctionParameter) continue;
                is_ptr = func_param_is_ptr(c, pin->w[1], &pe);
                if (type_name(c, pe, pt, sizeof pt) != 0) return -1;
                snprintf(pn, sizeof pn, "v%u", pin->w[2]);
                set_name(c, pin->w[2], pn);
                gf(c, "%s%s%s %s", sep,
                   is_ptr ? (func_param_written(c, f, pin->w[2]) ? "inout " : "in ")
                          : "",
                   pt, pn);
                sep = ", ";
            }
            gf(c, ") {\n");
            c->f = f;
            c->in_func = 1;
            declare_phis(c, 1);
            emit_region(c, m->insns[f->first_block].w[1], 0, 1);
            c->in_func = 0;
            c->f = save_f;
            if (c->declined) return -1;
            gf(c, "}\n\n");
        }
    }
    gf(c, "\n");
    return c->declined ? -1 : 0;
}

/* ---- top level ----------------------------------------------------------- */
static char *spirv_to_glsl_impl(spirv_module *m, const spirv_entry *e,
                    spirv_glsl_info *info, char *err, size_t errsz, int cpu)
{
    gctx c;
    spirv_func *f;
    uint32_t i, first_func, first_label;
    char *out;

    if (err && errsz) err[0] = '\0';
    if (!m || !e || !info) { if (err && errsz) snprintf(err, errsz, "bad args"); return NULL; }
    memset(&c, 0, sizeof(c));
    memset(info, 0, sizeof(*info));
    c.m = m;
    c.ep = (const spirv_ep *)e;
    c.info = info;
    c.cpu = cpu;
    info->exec_model = e->exec_model;

    f = spirv_func_find(m, c.ep->id);
    if (!f || f->first_block == 0xffffffffu) {
        if (err && errsz) snprintf(err, errsz, "entry function not found");
        return NULL;
    }
    c.f = f;
    info->local_size[0] = e->local_size[0];
    info->local_size[1] = e->local_size[1];
    info->local_size[2] = e->local_size[2];

    c.name = (char **)calloc(m->bound ? m->bound : 1, sizeof(char *));
    c.is_ptr = (uint8_t *)calloc(m->bound ? m->bound : 1, 1);
    c.sdecl = (uint8_t *)calloc(m->bound ? m->bound : 1, 1);
    if (cpu) c.flat_var = (uint8_t *)calloc(m->bound ? m->bound : 1, 1);
    if (!c.name || !c.is_ptr || !c.sdecl || (cpu && !c.flat_var)) {
        decl(&c, "out of memory"); goto done;
    }

    /* ---- header ---- */
    gf(&c, "#version 310 es\n");
    gf(&c, "precision highp float;\nprecision highp int;\nprecision highp sampler2D;\n\n");
    gf(&c, STRUCT_MARK);
    if (e->exec_model == SPIRV_EXEC_GLCOMPUTE) {
        uint32_t lx = e->local_size[0] ? e->local_size[0] : 1;
        uint32_t ly = e->local_size[1] ? e->local_size[1] : 1;
        uint32_t lz = e->local_size[2] ? e->local_size[2] : 1;
        if (lx * ly * lz > 256) { decl(&c, "workgroup too large for V3D CSD"); goto done; }
        gf(&c, "layout(local_size_x = %u, local_size_y = %u, local_size_z = %u) in;\n\n",
           lx, ly, lz);
    }

    /* ---- module-scope resources (everything before the first function) ---- */
    first_func = m->nfuncs ? m->funcs[0].start : m->ninsns;
    for (i = 0; i < m->ninsns && i < first_func && !c.declined; i++) {
        if (m->insns[i].op == OpVariable) {
            if (declare_global_var(&c, &m->insns[i]) != 0) goto done;
        }
    }
    if (c.declined) goto done;
    gf(&c, "\n");

    /* CPU stages share the same helper-function lowering as geometry kernels. */
    if (cpu && emit_functions(&c) != 0) goto done;

    /* ---- main ---- */
    gf(&c, cpu && c.pos_block ? "void cpu_main() {\n" : "void main() {\n");
    declare_phis(&c, 1);
    first_label = m->insns[f->first_block].w[1];
    emit_region(&c, first_label, 0, 1);
    gf(&c, "}\n");
    if (cpu && c.pos_block)
        gf(&c, "void main() { cpu_main(); gl_Position = vkPerVertex.m%u; }\n",
           c.pos_block_member);
    info->num_flat = c.nflat;
    memcpy(info->flat, c.flat, (size_t)c.nflat * sizeof(c.flat[0]));

done:
    if (c.declined) {
        if (err && errsz) snprintf(err, errsz, "%s", c.err[0] ? c.err : "declined");
        free(c.buf);
        out = NULL;
    } else {
        out = splice_structs(&c);   /* hand ownership to the caller */
        if (!out) free(c.buf);
    }
    if (c.name) {
        uint32_t k;
        for (k = 0; k < m->bound; k++) free(c.name[k]);
        free(c.name);
    }
    free(c.is_ptr);
    free(c.flat_var);
    free(c.sbuf);
    free(c.sdecl);
    return out;
}

char *spirv_to_glsl(spirv_module *m, const spirv_entry *e,
                    spirv_glsl_info *info, char *err, size_t errsz)
{
    return spirv_to_glsl_impl(m, e, info, err, errsz, 0);
}

char *spirv_to_glsl_cpu(spirv_module *m, const spirv_entry *e,
                        spirv_glsl_info *info, char *err, size_t errsz)
{
    return spirv_to_glsl_impl(m, e, info, err, errsz, 1);
}

/* ==========================================================================
 * Geometry-kernel generation mode (see spirv_to_glsl.h / spirv_to_geom_kernels)
 * ========================================================================== */

/* Verify an interface variable is a 32-bit float scalar or 2/3/4-vector and
 * report its component count; anything else declines (the attribute/varying
 * streams are plain float[]). */
static int iface_float_comps(gctx *c, uint32_t tid, uint32_t *comps)
{
    spirv_type *t = spirv_type_find(c->m, tid);
    if (!t) return decl(c, "bad interface type");
    if (t->op == OpTypeFloat && t->width == 32) { *comps = 1; return 0; }
    if (t->op == OpTypeVector) {
        spirv_type *e = spirv_type_find(c->m, t->elem);
        if (e && e->op == OpTypeFloat && e->width == 32 &&
            t->comps >= 1 && t->comps <= 4) { *comps = t->comps; return 0; }
    }
    return decl(c, "kernel interface must be a float scalar/vector");
}

/* The ".xyzw" selector for component k, or "" for a scalar. */
static const char *comp_sel(uint32_t comps, uint32_t k, char *buf, size_t n)
{
    if (comps == 1) { buf[0] = '\0'; return buf; }
    snprintf(buf, n, ".%c", "xyzw"[k]);
    return buf;
}

/* Flatten a Uniform-buffer or push-constant block into standalone default-block
 * uniforms, one per struct member, recording each in c->flat so the backend can
 * fill it from the bound host buffer / push snapshot.  Only scalar, 2/3/4-vector
 * and CONTIGUOUS square-matrix members are supported (a matrix whose columns are
 * padded, i.e. MatrixStride != rows*4, is declined); a nested struct or array
 * member is declined.  Member byte offsets come straight from the SPIR-V Offset
 * decoration, matching what the software interpreter reads exactly. */
static int flatten_block(gctx *c, uint32_t id, uint32_t struct_tid,
                         int set, int binding, int is_push)
{
    spirv_type *st = spirv_type_find(c->m, struct_tid);
    int32_t di = (struct_tid < c->m->bound) ? c->m->def_at[struct_tid] : -1;
    spirv_insn *in;
    uint32_t k, nm;

    if (!st || st->op != OpTypeStruct || di < 0)
        return decl(c, "UBO/push block is not a struct");
    in = &c->m->insns[di];
    nm = in->wc - 2;

    for (k = 0; k < nm; k++) {
        uint32_t mt = in->w[2 + k];
        spirv_type *t = spirv_type_find(c->m, mt);
        char tn[32], un[32];
        uint32_t comps, off;
        spirv_glsl_flat *fl;

        if (!t) return decl(c, "bad UBO/push member type");
        if (t->op == OpTypeFloat || t->op == OpTypeInt || t->op == OpTypeBool) {
            if (t->op != OpTypeBool && t->width != 32)
                return decl(c, "only 32-bit UBO/push scalars supported");
            comps = 1;
        } else if (t->op == OpTypeVector) {
            spirv_type *e = spirv_type_find(c->m, t->elem);
            if (t->comps < 2 || t->comps > 4 || !e || e->width != 32)
                return decl(c, "unsupported UBO/push vector member");
            comps = t->comps;
        } else if (t->op == OpTypeMatrix) {
            spirv_type *colv = spirv_type_find(c->m, t->elem);
            uint32_t rows, stride;
            if (!colv || colv->op != OpTypeVector)
                return decl(c, "bad UBO/push matrix member");
            rows = colv->comps;
            stride = (uint32_t)spirv_deco_int(c->m, mt, 0xffffffffu, DecoMatrixStride, 0);
            if (c->cpu) {
                if (spirv_deco_find(c->m, struct_tid, k, DecoRowMajor))
                    return decl(c, "row-major UBO/push matrix unsupported");
                stride = (uint32_t)spirv_deco_int(c->m, struct_tid, k, DecoMatrixStride, 0);
            }
            if (!stride) stride = rows * 4u;
            if (stride != rows * 4u)
                return decl(c, "non-contiguous UBO/push matrix member");
            comps = t->comps * rows;   /* mat4 -> 16 */
        } else {
            return decl(c, "nested struct / array UBO/push member unsupported");
        }
        if (type_name_raw(c, mt, tn, sizeof tn) != 0) return -1;

        off = (uint32_t)spirv_deco_int(c->m, struct_tid, k, DecoOffset, 0);
        if (is_push) snprintf(un, sizeof un, "pc%u_m%u", off, k);
        else         snprintf(un, sizeof un, "u%d_%d_m%u", set, binding, k);
        gf(c, "uniform %s %s;\n", tn, un);

        if (c->nflat >= SPIRV_MAX_FLAT) return decl(c, "too many UBO/push members");
        fl = &c->flat[c->nflat++];
        snprintf(fl->name, sizeof fl->name, "%s", un);
        fl->set = (uint32_t)set; fl->binding = (uint32_t)binding;
        fl->offset = off; fl->comps = comps;
        fl->is_push = (uint8_t)(is_push ? 1 : 0);
        fl->var = id; fl->member = k;
    }

    set_name(c, id, "");      /* sentinel: only ever used as an access-chain base */
    if (c->flat_var) c->flat_var[id] = 1;
    c->is_ptr[id] = 1;
    return 0;
}

/* Declare a struct interface block (an Input/Output struct such as ImGui's
 * `{vec4 Color; vec2 UV;}`) as a GLSL struct-typed harness variable.  Each
 * member must be a 32-bit float scalar/vector and occupies one consecutive
 * SPIR-V location, matching spirv_interp.c fill_input / copyback_outputs.  The
 * struct type is emitted here (during the global scan) so it precedes every
 * function that references it; member access chains resolve to `.mN` via
 * build_access_chain / member_sel. */
static int declare_iface_block(gctx *c, uint32_t id, uint32_t struct_tid,
                               int loc, int is_out)
{
    spirv_type *st = spirv_type_find(c->m, struct_tid);
    char nm[32], stn[16];
    uint32_t mj;
    int l = loc;
    kern_iface *ki;

    if (is_out && c->mode == GM_RASTER)
        return decl(c, "struct fragment output unsupported");
    if (!st || st->nmembers == 0 || st->nmembers > KIFACE_MAX_MEMBERS)
        return decl(c, "interface block member count unsupported");

    if (is_out) {
        if (c->nkout >= SPIRV_MAX_LOCATIONS) return decl(c, "too many vertex outputs");
        ki = &c->kout[c->nkout];
    } else {
        if (c->nkin >= SPIRV_MAX_LOCATIONS) return decl(c, "too many inputs");
        ki = &c->kin[c->nkin];
    }
    memset(ki, 0, sizeof(*ki));
    ki->id = id; ki->loc = loc; ki->is_struct = 1;
    for (mj = 0; mj < st->nmembers; mj++) {
        uint32_t mt = struct_member_type(c, struct_tid, mj);
        uint32_t mc = 0;
        if (iface_float_comps(c, mt, &mc) != 0) return -1;
        if (type_name_raw(c, mt, ki->mtn[mj], sizeof ki->mtn[mj]) != 0) return -1;
        ki->mcomps[mj] = mc;
        ki->mloc[mj] = l;
        l += 1;   /* a float scalar/vector member consumes exactly one location */
    }
    ki->nmembers = (int)st->nmembers;

    snprintf(nm, sizeof nm, is_out ? "ko%d" : "ki%d", loc);
    snprintf(stn, sizeof stn, "S%s", nm);
    snprintf(ki->pname, sizeof ki->pname, "%s", nm);
    snprintf(ki->tn, sizeof ki->tn, "%s", stn);

    gf(c, "struct %s {\n", stn);
    for (mj = 0; mj < st->nmembers; mj++)
        gf(c, "    %s m%u;\n", ki->mtn[mj], mj);
    gf(c, "};\n");

    set_name(c, id, nm);
    c->is_ptr[id] = 1;
    if (is_out) c->nkout++; else c->nkin++;
    return 0;
}

/* Handle the gl_PerVertex output interface block: Vulkan GLSL wraps the
 * position in `out gl_PerVertex { vec4 gl_Position; };`, so the variable has no
 * Location decoration and its MEMBERS carry the BuiltIn decorations.  Only
 * gl_Position is meaningful to the geometry kernels, so record its member index
 * and declare a matching GLSL struct type + harness variable (vkPerVertex);
 * gen_xform_kernel aliases vkPosition to the Position member after the call. */
static int declare_pervertex_block(gctx *c, uint32_t id, uint32_t struct_tid)
{
    spirv_type *st = spirv_type_find(c->m, struct_tid);
    uint32_t mj;
    int pos_member = -1;

    if (c->mode != GM_XFORM && !(c->cpu && c->ep->exec_model == SPIRV_EXEC_VERTEX))
        return decl(c, "gl_PerVertex block on a non-vertex kernel");
    if (!st || st->nmembers == 0 || st->nmembers > KIFACE_MAX_MEMBERS)
        return decl(c, "bad gl_PerVertex block");

    for (mj = 0; mj < st->nmembers; mj++) {
        uint32_t mt = struct_member_type(c, struct_tid, mj);
        spirv_type *mtt = spirv_type_find(c->m, mt);
        uint32_t mc = 0;
        int mb = spirv_deco_int(c->m, struct_tid, mj, DecoBuiltIn, -1);
        /* glslang pads gl_PerVertex with ClipDistance/CullDistance float
         * arrays even when the shader never touches them; accept float
         * arrays so plain vertex shaders still qualify (the harness only
         * reads the gl_Position member). */
        if (mtt && mtt->op == OpTypeArray) {
            spirv_type *ae = spirv_type_find(c->m, mtt->elem);
            if (!ae || ae->op != OpTypeFloat || ae->width != 32)
                return decl(c, "gl_PerVertex array member must be float");
        } else if (iface_float_comps(c, mt, &mc) != 0) return -1;
        if (mb == BiPosition) pos_member = (int)mj;
    }
    if (pos_member < 0)
        return decl(c, "gl_PerVertex block without gl_Position");

    gf(c, "struct vkPerVertex_t {\n");
    for (mj = 0; mj < st->nmembers; mj++) {
        uint32_t mt = struct_member_type(c, struct_tid, mj);
        spirv_type *mtt = spirv_type_find(c->m, mt);
        char tn[12];
        if (mtt && mtt->op == OpTypeArray) {
            gf(c, "    float m%u[%u];\n", mj, mtt->count);
            continue;
        }
        if (type_name_raw(c, mt, tn, sizeof tn) != 0) return -1;
        gf(c, "    %s m%u;\n", tn, mj);
    }
    gf(c, "};\n");

    c->has_position = 1;
    c->pos_block = 1;
    c->pos_block_member = (uint32_t)pos_member;
    set_name(c, id, "vkPerVertex");
    c->is_ptr[id] = 1;
    return 0;
}

/* Declare one module-scope OpVariable for a generated kernel.  Interface
 * variables are RECORDED (not emitted as GLSL in/out) and bound to harness
 * parameter names; samplers are emitted as TMU uniforms (raster pass only);
 * everything else on the graphics path declines. */
static int declare_global_var_kernel(gctx *c, const spirv_insn *in)
{
    uint32_t ptrtype = in->w[1], id = in->w[2];
    uint32_t storage = (in->wc >= 4) ? in->w[3] : 0;
    spirv_type *pt = spirv_type_find(c->m, ptrtype);
    uint32_t pointee = pt ? pt->elem : 0;
    spirv_type *bt = spirv_type_find(c->m, pointee);
    int set     = spirv_deco_int(c->m, id, 0xffffffffu, DecoDescriptorSet, 0);
    int binding = spirv_deco_int(c->m, id, 0xffffffffu, DecoBinding, -1);
    int loc     = spirv_deco_int(c->m, id, 0xffffffffu, DecoLocation, -1);
    int builtin = spirv_deco_int(c->m, id, 0xffffffffu, DecoBuiltIn, -1);
    char nm[32], tn[12];
    uint32_t comps;
    int j;

    if (!pt) return decl(c, "bad variable pointer type");

    switch (storage) {
    case SC_Input:
    case SC_Output: {
        int is_out = (storage == SC_Output);
        if (builtin >= 0) {
            if (c->mode == GM_XFORM) {
                if (!is_out && builtin == BiVertexIndex) {
                    c->has_vertexid = 1; set_name(c, id, "vkVertexIndex");
                    c->is_ptr[id] = 1; return 0;
                }
                if (is_out && builtin == BiPosition) {
                    c->has_position = 1; set_name(c, id, "vkPosition");
                    c->is_ptr[id] = 1; return 0;
                }
                return decl(c, "unsupported vertex built-in");
            } else { /* GM_RASTER */
                if (!is_out && builtin == BiFragCoord) {
                    c->has_fragcoord = 1; c->fragcoord_id = id;
                    set_name(c, id, "vkFragCoord");
                    c->is_ptr[id] = 1; return 0;
                }
                if (!is_out && builtin == BiFrontFacing) {
                    c->has_frontfacing = 1; set_name(c, id, "vkFrontFacing");
                    c->is_ptr[id] = 1; return 0;
                }
                return decl(c, "unsupported fragment built-in");
            }
        }
        if (loc < 0) {
            /* no location + no var-level builtin: the gl_PerVertex output block
             * (its members carry the BuiltIn decorations instead). */
            if (is_out && bt && bt->op == OpTypeStruct)
                return declare_pervertex_block(c, id, pointee);
            return decl(c, "interface variable without a location");
        }
        {
            spirv_type *st = spirv_type_find(c->m, pointee);
            if (st && st->op == OpTypeStruct)
                return declare_iface_block(c, id, pointee, loc, is_out);
        }
        if (iface_float_comps(c, pointee, &comps) != 0) return -1;
        if (type_name_raw(c, pointee, tn, sizeof tn) != 0) return -1;
        if (is_out && c->mode == GM_RASTER) {
            /* the single fragment colour attachment */
            if (c->has_color) return decl(c, "multiple fragment outputs unsupported");
            if (comps != 4) return decl(c, "fragment output must be a vec4");
            c->has_color = 1; set_name(c, id, "vkColor"); c->is_ptr[id] = 1;
            return 0;
        }
        /* The kernel harness parameter name is always "ko%d"/"ki%d"; format it
         * into a right-sized buffer so GCC sees it fits pname[24] (nm[32] is
         * shared with the sampler "v%u" path below and triggers a bogus
         * -Wformat-truncation when copied wholesale). */
        snprintf(nm, 12, is_out ? "ko%d" : "ki%d", loc);
        set_name(c, id, nm);
        c->is_ptr[id] = 1;
        if (is_out) {
            if (c->nkout >= SPIRV_MAX_LOCATIONS) return decl(c, "too many vertex outputs");
            j = c->nkout++;
            c->kout[j].id = id; c->kout[j].loc = loc; c->kout[j].comps = comps;
            snprintf(c->kout[j].tn, sizeof c->kout[j].tn, "%s", tn);
            snprintf(c->kout[j].pname, sizeof c->kout[j].pname, "%s", nm);
        } else {
            if (c->nkin >= SPIRV_MAX_LOCATIONS) return decl(c, "too many inputs");
            j = c->nkin++;
            c->kin[j].id = id; c->kin[j].loc = loc; c->kin[j].comps = comps;
            snprintf(c->kin[j].tn, sizeof c->kin[j].tn, "%s", tn);
            snprintf(c->kin[j].pname, sizeof c->kin[j].pname, "%s", nm);
        }
        return 0;
    }
    case SC_UniformConstant: {
        if (c->mode != GM_RASTER)
            return decl(c, "sampler/image in a vertex kernel unsupported");
        if (set != 0) return decl(c, "descriptor set != 0 unsupported on GPU path");
        if (binding < 0) return decl(c, "sampler without a binding");
        if (!bt || (bt->op != OpTypeSampledImage && bt->op != OpTypeImage))
            return decl(c, "unsupported uniform-constant on GPU geom path");
        if (c->nsampler >= SPIRV_GEOM_MAX_SAMPLERS)
            return decl(c, "more than 4 fragment samplers");
        snprintf(nm, sizeof nm, "v%u", id);
        if (c->soft_tex) {
            /* software-sampled texture: the texel words ride an SSBO (binding
             * 4+unit; binding 3 is the params page on that backend) and the
             * size/filter ride default-block uniforms packed per draw. */
            if (c->nsampler >= 3)
                return decl(c, "more than 3 soft textures");
            gf(c, "layout(std430, binding = %d) buffer PglCsTex%d { uint tex%d[]; };\n",
               4 + c->nsampler, c->nsampler, c->nsampler);
            gf(c, "uniform int uTexW%d;\nuniform int uTexH%d;\nuniform int uTexLin%d;\n",
               c->nsampler, c->nsampler, c->nsampler);
        } else {
            gf(c, "layout(binding = %d) uniform sampler2D %s;\n", binding, nm);
        }
        set_name(c, id, nm);
        c->is_ptr[id] = 1;
        c->sampler_set[c->nsampler] = (uint32_t)set;
        c->sampler_binding[c->nsampler] = (uint32_t)binding;
        c->sampler_var[c->nsampler] = id;
        c->nsampler++;
        return 0;
    }
    case SC_Uniform:
    case SC_PushConstant: {
        int is_push = (storage == SC_PushConstant);
        if (!is_push) {
            if (set != 0) return decl(c, "descriptor set != 0 unsupported on GPU path");
            if (binding < 0) return decl(c, "uniform buffer without a binding");
        }
        return flatten_block(c, id, pointee, set, binding, is_push);
    }
    case SC_StorageBuffer:
        return decl(c, "storage buffer unsupported on GPU geom path");
    default:
        return decl(c, "unsupported storage class on GPU geom path");
    }
}

/* Set up a kernel-mode gctx for one module + entry.  Returns 0 on success. */
static int kern_init(gctx *c, spirv_module *m, const spirv_entry *e, int mode,
                     spirv_glsl_info *scratch)
{
    spirv_func *f;
    memset(c, 0, sizeof(*c));
    c->m = m; c->ep = (const spirv_ep *)e; c->mode = mode; c->info = scratch;
    f = spirv_func_find(m, c->ep->id);
    if (!f || f->first_block == 0xffffffffu) return -1;
    c->f = f;
    c->name = (char **)calloc(m->bound ? m->bound : 1, sizeof(char *));
    c->is_ptr = (uint8_t *)calloc(m->bound ? m->bound : 1, 1);
    c->flat_var = (uint8_t *)calloc(m->bound ? m->bound : 1, 1);
    c->sdecl = (uint8_t *)calloc(m->bound ? m->bound : 1, 1);
    c->phi_dead = (uint8_t *)calloc(m->bound ? m->bound : 1, 1);
    c->var_dead = (uint8_t *)calloc(m->bound ? m->bound : 1, 1);
    if (!c->name || !c->is_ptr || !c->flat_var || !c->sdecl || !c->phi_dead || !c->var_dead) { decl(c, "out of memory"); return -1; }
    mark_dead_phis(c);
    mark_dead_vars(c);
    return 0;
}

static void kern_free(gctx *c)
{
    if (c->name) {
        uint32_t k;
        for (k = 0; k < c->m->bound; k++) free(c->name[k]);
        free(c->name);
    }
    free(c->is_ptr);
    free(c->flat_var);
    free(c->phi_dead);
    free(c->var_dead);
    free(c->sbuf);
    free(c->sdecl);
}

/* Scan the module-scope OpVariables before the first function body. */
static int kern_scan_globals(gctx *c)
{
    spirv_module *m = c->m;
    uint32_t i, first_func = m->nfuncs ? m->funcs[0].start : m->ninsns;
    for (i = 0; i < m->ninsns && i < first_func && !c->declined; i++)
        if (m->insns[i].op == OpVariable)
            if (declare_global_var_kernel(c, &m->insns[i]) != 0) return -1;
    return c->declined ? -1 : 0;
}

/* ---- pass 1: per-vertex transform kernel -------------------------------- */
static char *gen_xform_kernel(spirv_module *m, const spirv_entry *e,
                              spirv_geom_layout *L, char *err, size_t errsz)
{
    gctx c;
    spirv_glsl_info scratch;
    uint32_t first_label, aoff = 0, voff = 8, nvar = 0;
    char *out = NULL, sel[8];
    int j, k;
    const char *sep;

    if (err && errsz) err[0] = '\0';
    memset(&scratch, 0, sizeof(scratch));
    if (kern_init(&c, m, e, GM_XFORM, &scratch) != 0) {
        if (err && errsz) snprintf(err, errsz, "vertex entry not found");
        return NULL;
    }

    gf(&c, "#version 310 es\n");
    /* SSBO blocks 0=vout 1=vattr; software-sampled textures ride 2+unit on
     * backends without a TMU port (a plain comment elsewhere). */
    gf(&c, "// pglc_tex_base:2\n");
    gf(&c, "precision highp float;\nprecision highp int;\nprecision highp sampler2D;\n\n");
    gf(&c, STRUCT_MARK);
    gf(&c, "layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;\n\n");

    if (kern_scan_globals(&c) != 0) goto done;
    if (!c.has_position) { decl(&c, "vertex shader does not write gl_Position"); goto done; }
    if (emit_functions(&c) != 0) goto done;

    /* carry this stage's flattened UBO/push members into the layout (the raster
     * stage merges its own on top, de-duplicated by name) */
    L->num_flat = c.nflat;
    memcpy(L->flat, c.flat, sizeof(c.flat[0]) * (size_t)c.nflat);

    /* attribute / vout layout (struct interface blocks expand to one slot per
     * member, matching the consecutive locations recorded by declare_iface_block) */
    {
        int na = 0, nv = 0, mk;
        for (j = 0; j < c.nkin; j++) {
            int nm = c.kin[j].is_struct ? c.kin[j].nmembers : 1;
            for (mk = 0; mk < nm; mk++) {
                uint32_t mc = c.kin[j].is_struct ? c.kin[j].mcomps[mk] : c.kin[j].comps;
                int      ml = c.kin[j].is_struct ? c.kin[j].mloc[mk]   : c.kin[j].loc;
                if (na >= SPIRV_MAX_LOCATIONS) { decl(&c, "too many attribute slots"); goto done; }
                L->attrs[na].location = (uint32_t)ml;
                L->attrs[na].offset = aoff;
                L->attrs[na].comps = mc;
                aoff += mc; na++;
            }
        }
        L->num_attrs = na;
        L->attr_stride = aoff;
        for (j = 0; j < c.nkout; j++) {
            int nm = c.kout[j].is_struct ? c.kout[j].nmembers : 1;
            for (mk = 0; mk < nm; mk++) {
                uint32_t mc = c.kout[j].is_struct ? c.kout[j].mcomps[mk] : c.kout[j].comps;
                int      ml = c.kout[j].is_struct ? c.kout[j].mloc[mk]   : c.kout[j].loc;
                if (nv >= SPIRV_MAX_LOCATIONS) { decl(&c, "too many varying slots"); goto done; }
                L->varyings[nv].location = (uint32_t)ml;
                L->varyings[nv].offset = voff;
                L->varyings[nv].comps = mc;
                voff += mc; nvar += mc; nv++;
            }
        }
        L->num_varyings = nv;
    }
    L->vout_stride = 8 + 4 * ((nvar + 3) / 4);
    L->uses_vertex_id = c.has_vertexid;

    gf(&c, "layout(std430, binding = 0) buffer PglCsVout { float vout[]; };\n");
    gf(&c, "layout(std430, binding = 1) buffer PglCsAttr { float vattr[]; };\n\n");
    gf(&c, "uniform vec4 uVpOffsetScale;\n");   /* (vp.x, vp.y, vp.w*0.5, vp.h*0.5) */
    gf(&c, "uniform vec2 uVpDepth;\n");         /* (minDepth, maxDepth-minDepth)    */
    gf(&c, "uniform int  uVertCount;\n");
    gf(&c, "uniform int  uVertexBase;\n\n");

    /* the user VS body, interface redirected onto parameters */
    sep = "";
    gf(&c, "void vk_vs(");
    for (j = 0; j < c.nkin; j++) { gf(&c, "%sin %s %s", sep, c.kin[j].tn, c.kin[j].pname); sep = ", "; }
    if (c.has_vertexid) { gf(&c, "%sin int vkVertexIndex", sep); sep = ", "; }
    if (c.pos_block) { gf(&c, "%sinout vkPerVertex_t vkPerVertex", sep); sep = ", "; }
    else             { gf(&c, "%sinout vec4 vkPosition", sep); sep = ", "; }
    for (j = 0; j < c.nkout; j++) { gf(&c, "%sinout %s %s", sep, c.kout[j].tn, c.kout[j].pname); sep = ", "; }
    gf(&c, ") {\n");
    declare_phis(&c, 1);
    first_label = m->insns[c.f->first_block].w[1];
    emit_region(&c, first_label, 0, 1);
    if (c.declined) goto done;
    gf(&c, "}\n\n");

    /* main(): one invocation per vertex */
    gf(&c, "void main() {\n");
    gf(&c, "    int vkVid = int(gl_WorkGroupID.x) * 64 + int(gl_LocalInvocationID.y) * 8 + int(gl_LocalInvocationID.x);\n");
    gf(&c, "    if (vkVid >= uVertCount) return;\n");
    if (L->attr_stride) gf(&c, "    int abase = vkVid * %u;\n", L->attr_stride);
    {
        int as = 0, mk;
        for (j = 0; j < c.nkin; j++) {
            if (c.kin[j].is_struct) {
                gf(&c, "    %s %s = %s(", c.kin[j].tn, c.kin[j].pname, c.kin[j].tn);
                for (mk = 0; mk < c.kin[j].nmembers; mk++) {
                    uint32_t off = L->attrs[as].offset, mc = c.kin[j].mcomps[mk], q;
                    gf(&c, "%s", mk ? ", " : "");
                    if (mc == 1) gf(&c, "vattr[abase + %u]", off);
                    else {
                        gf(&c, "%s(", c.kin[j].mtn[mk]);
                        for (q = 0; q < mc; q++) gf(&c, "%svattr[abase + %u]", q ? ", " : "", off + q);
                        gf(&c, ")");
                    }
                    as++;
                }
                gf(&c, ");\n");
            } else {
                uint32_t off = L->attrs[as].offset, comps = c.kin[j].comps;
                if (comps == 1) {
                    gf(&c, "    %s %s = vattr[abase + %u];\n", c.kin[j].tn, c.kin[j].pname, off);
                } else {
                    gf(&c, "    %s %s = %s(", c.kin[j].tn, c.kin[j].pname, c.kin[j].tn);
                    for (k = 0; k < (int)comps; k++)
                        gf(&c, "%svattr[abase + %u]", k ? ", " : "", off + (uint32_t)k);
                    gf(&c, ");\n");
                }
                as++;
            }
        }
    }
    if (c.pos_block) gf(&c, "    vkPerVertex_t vkPerVertex;\n");
    else             gf(&c, "    vec4 vkPosition = vec4(0.0);\n");
    for (j = 0; j < c.nkout; j++) {
        if (c.kout[j].is_struct) {
            int mk;
            gf(&c, "    %s %s = %s(", c.kout[j].tn, c.kout[j].pname, c.kout[j].tn);
            for (mk = 0; mk < c.kout[j].nmembers; mk++)
                gf(&c, "%s%s(0.0)", mk ? ", " : "", c.kout[j].mtn[mk]);
            gf(&c, ");\n");
        } else {
            gf(&c, "    %s %s = %s(0.0);\n", c.kout[j].tn, c.kout[j].pname, c.kout[j].tn);
        }
    }
    sep = "";
    gf(&c, "    vk_vs(");
    for (j = 0; j < c.nkin; j++) { gf(&c, "%s%s", sep, c.kin[j].pname); sep = ", "; }
    if (c.has_vertexid) { gf(&c, "%svkVid + uVertexBase", sep); sep = ", "; }
    gf(&c, "%s%s", sep, c.pos_block ? "vkPerVertex" : "vkPosition"); sep = ", ";
    for (j = 0; j < c.nkout; j++) { gf(&c, "%s%s", sep, c.kout[j].pname); sep = ", "; }
    gf(&c, ");\n");
    if (c.pos_block)
        gf(&c, "    vec4 vkPosition = vkPerVertex.m%u;\n", c.pos_block_member);
    /* viewport transform + pack (Vulkan conventions, matching transform_vertex) */
    gf(&c, "    float w = vkPosition.w;\n");
    gf(&c, "    float iw = (w > 0.0) ? (1.0 / w) : 0.0;\n");
    gf(&c, "    float ndcx = vkPosition.x * iw;\n");
    gf(&c, "    float ndcy = vkPosition.y * iw;\n");
    gf(&c, "    float ndcz = vkPosition.z * iw;\n");
    gf(&c, "    float sx = uVpOffsetScale.x + uVpOffsetScale.z * (ndcx + 1.0);\n");
    gf(&c, "    float sy = uVpOffsetScale.y + uVpOffsetScale.w * (ndcy + 1.0);\n");
    gf(&c, "    float sz = uVpDepth.x + ndcz * uVpDepth.y;\n");
    gf(&c, "    int vbase = vkVid * %u;\n", L->vout_stride);
    gf(&c, "    vout[vbase + 0] = sx;\n");
    gf(&c, "    vout[vbase + 1] = sy;\n");
    gf(&c, "    vout[vbase + 2] = sz;\n");
    gf(&c, "    vout[vbase + 3] = iw;\n");
    gf(&c, "    vout[vbase + 4] = 0.0;\n");
    gf(&c, "    vout[vbase + 5] = 0.0;\n");
    gf(&c, "    vout[vbase + 6] = 0.0;\n");
    gf(&c, "    vout[vbase + 7] = 0.0;\n");
    {
        int vs = 0, mk;
        for (j = 0; j < c.nkout; j++) {
            if (c.kout[j].is_struct) {
                for (mk = 0; mk < c.kout[j].nmembers; mk++) {
                    uint32_t off = L->varyings[vs].offset, mc = c.kout[j].mcomps[mk];
                    for (k = 0; k < (int)mc; k++) {
                        comp_sel(mc, (uint32_t)k, sel, sizeof sel);
                        gf(&c, "    vout[vbase + %u] = %s.m%d%s;\n", off + (uint32_t)k, c.kout[j].pname, mk, sel);
                    }
                    vs++;
                }
            } else {
                uint32_t off = L->varyings[vs].offset, comps = c.kout[j].comps;
                for (k = 0; k < (int)comps; k++) {
                    comp_sel(comps, (uint32_t)k, sel, sizeof sel);
                    gf(&c, "    vout[vbase + %u] = %s%s;\n", off + (uint32_t)k, c.kout[j].pname, sel);
                }
                vs++;
            }
        }
    }
    gf(&c, "}\n");

done:
    if (c.declined) {
        if (err && errsz) snprintf(err, errsz, "%s", c.err[0] ? c.err : "declined");
        free(c.buf);
        out = NULL;
    } else {
        out = splice_structs(&c);
        if (!out) free(c.buf);
    }
    kern_free(&c);
    return out;
}

/* Find the vout float offset of the VS varying at `loc`, or -1. */
static int find_varying_off(const spirv_geom_layout *L, int loc, uint32_t *comps)
{
    int j;
    for (j = 0; j < L->num_varyings; j++)
        if ((int)L->varyings[j].location == loc) {
            *comps = L->varyings[j].comps;
            return (int)L->varyings[j].offset;
        }
    return -1;
}

/* Emit the per-vertex hoisted vout loads for one interpolated varying.  off is
 * the vout float offset, comps the component count, tag a unique local suffix. */
static void emit_vary_loads(gctx *c, uint32_t vstride, int off, uint32_t comps,
                            const char *tag)
{
    uint32_t k;
    for (k = 0; k < comps; k++) {
        gf(c, "    float h%s%u_0 = vout[i0 * %u + %d];\n", tag, k, vstride, off + (int)k);
        gf(c, "    float h%s%u_1 = vout[i1 * %u + %d];\n", tag, k, vstride, off + (int)k);
        gf(c, "    float h%s%u_2 = vout[i2 * %u + %d];\n", tag, k, vstride, off + (int)k);
    }
}

/* Emit the perspective-correct interpolation of one hoisted varying into the
 * local `dst` (type tn, comps components), inside the pixel loop. */
static void emit_vary_interp(gctx *c, const char *tn, uint32_t comps,
                             const char *tag, const char *dst, int ind)
{
    uint32_t k;
    char sel[8];
    indent(c, ind);
    if (comps == 1) {
        gf(c, "%s %s = (b0 * h%s0_0 * iw0 + b1 * h%s0_1 * iw1 + b2 * h%s0_2 * iw2) * rw;\n",
           tn, dst, tag, tag, tag);
        return;
    }
    gf(c, "%s %s = %s(", tn, dst, tn);
    for (k = 0; k < comps; k++) {
        gf(c, "%s(b0 * h%s%u_0 * iw0 + b1 * h%s%u_1 * iw1 + b2 * h%s%u_2 * iw2) * rw",
           k ? ", " : "", tag, k, tag, k, tag, k);
    }
    gf(c, ");\n");
    (void)sel;
}

/* Emit the per-pixel-per-triangle resolve body shared by the two pixel-owned
 * raster shapes: given the locals P, px, py, idx, cw, zw, cread, cdirty and
 * zdirty and the current triangle index `tri`, reject, cover, interpolate,
 * shade, depth-test against zw and blend into cw.  Uses `continue;` on every
 * rejected fragment, so emit it inside a triangle loop. */
static void emit_pixel_tri_body(gctx *c, int fs, uint32_t vstride,
                                const int *voff, char *tag)
{
    int j;
    const char *sep;

    gf(c, "        int i0 = tri * 3;\n");
    gf(c, "        int i1 = i0 + 1;\n");
    gf(c, "        int i2 = i0 + 2;\n");
    gf(c, "        vec2 s0 = vec2(vout[i0 * %u + 0], vout[i0 * %u + 1]);\n", vstride, vstride);
    gf(c, "        vec2 s1 = vec2(vout[i1 * %u + 0], vout[i1 * %u + 1]);\n", vstride, vstride);
    gf(c, "        vec2 s2 = vec2(vout[i2 * %u + 0], vout[i2 * %u + 1]);\n", vstride, vstride);
    gf(c, "        float area = edgef(s0, s1, s2);\n");
    gf(c, "        if (area == 0.0) continue;\n");
    gf(c, "        int front = (area < 0.0) ? 1 : 0;\n");
    gf(c, "        if (uCullMode == 3) continue;\n");
    gf(c, "        if (uCullMode == 2) { if ((uFrontCW == 1) ? (front == 1) : (front == 0)) continue; }\n");
    gf(c, "        else if (uCullMode == 1) { if ((uFrontCW == 1) ? (front == 0) : (front == 1)) continue; }\n");
    /* same bbox the per-triangle kernel sweeps (its clamps are the tile's) */
    gf(c, "        if (px < int(floor(min(s0.x, min(s1.x, s2.x))))) continue;\n");
    gf(c, "        if (px > int(ceil (max(s0.x, max(s1.x, s2.x))))) continue;\n");
    gf(c, "        if (py < int(floor(min(s0.y, min(s1.y, s2.y))))) continue;\n");
    gf(c, "        if (py > int(ceil (max(s0.y, max(s1.y, s2.y))))) continue;\n");
    gf(c, "        float w0 = edgef(s1, s2, P);\n");
    gf(c, "        float w1 = edgef(s2, s0, P);\n");
    gf(c, "        float w2 = edgef(s0, s1, P);\n");
    gf(c, "        if (area > 0.0) { if (w0 < 0.0 || w1 < 0.0 || w2 < 0.0) continue; }\n");
    gf(c, "        else            { if (w0 > 0.0 || w1 > 0.0 || w2 > 0.0) continue; }\n");
    gf(c, "        float iw0 = vout[i0 * %u + 3], iw1 = vout[i1 * %u + 3], iw2 = vout[i2 * %u + 3];\n",
       vstride, vstride, vstride);
    gf(c, "        if (iw0 <= 0.0 || iw1 <= 0.0 || iw2 <= 0.0) continue;\n");
    gf(c, "        float inv_area = 1.0 / area;\n");
    gf(c, "        float b0 = w0 * inv_area, b1 = w1 * inv_area, b2 = w2 * inv_area;\n");
    gf(c, "        float iw = b0 * iw0 + b1 * iw1 + b2 * iw2;\n");
    gf(c, "        if (iw <= 0.0) continue;\n");
    gf(c, "        float rw = 1.0 / iw;\n");
    gf(c, "        float z0 = vout[i0 * %u + 2], z1 = vout[i1 * %u + 2], z2 = vout[i2 * %u + 2];\n",
       vstride, vstride, vstride);
    gf(c, "        float z = b0 * z0 + b1 * z1 + b2 * z2;\n");
    /* varyings are loaded only for a covered pixel */
    if (fs) {
        for (j = 0; j < c->nkin; j++) {
            if (c->kin[j].is_struct) {
                int mk;
                for (mk = 0; mk < c->kin[j].nmembers; mk++) {
                    snprintf(tag, 16, "%d_%d_", j, mk);
                    if (c->kin[j].mvoff[mk] < 0) {
                        gf(c, "        %s m%d_%d = %s(0.0);\n", c->kin[j].mtn[mk], j, mk, c->kin[j].mtn[mk]);
                    } else {
                        char mt[24];
                        snprintf(mt, sizeof mt, "m%d_%d", j, mk);
                        emit_vary_loads(c, vstride, c->kin[j].mvoff[mk], c->kin[j].mcomps[mk], tag);
                        emit_vary_interp(c, c->kin[j].mtn[mk], c->kin[j].mcomps[mk], tag, mt, 2);
                    }
                }
                gf(c, "        %s %s = %s(", c->kin[j].tn, c->kin[j].pname, c->kin[j].tn);
                for (mk = 0; mk < c->kin[j].nmembers; mk++)
                    gf(c, "%sm%d_%d", mk ? ", " : "", j, mk);
                gf(c, ");\n");
            } else if (voff[j] < 0) {
                gf(c, "        %s %s = %s(0.0);\n", c->kin[j].tn, c->kin[j].pname, c->kin[j].tn);
            } else {
                snprintf(tag, 16, "%d_", j);
                emit_vary_loads(c, vstride, voff[j], c->kin[j].comps, tag);
                emit_vary_interp(c, c->kin[j].tn, c->kin[j].comps, tag, c->kin[j].pname, 2);
            }
        }
        gf(c, "        vec4 vkFragCoord = vec4(float(px) + 0.5, float(py) + 0.5, z, iw);\n");
        gf(c, "        bool vkFrontFacing = (front != 0);\n");
        gf(c, "        vec4 vkColor;\n");
        gf(c, "        bool vkKilled;\n");
        sep = "";
        gf(c, "        vk_fs(");
        for (j = 0; j < c->nkin; j++) { gf(c, "%s%s", sep, c->kin[j].pname); sep = ", "; }
        gf(c, "%svkFragCoord, vkFrontFacing, vkColor, vkKilled);\n", sep);
        gf(c, "        if (vkKilled) continue;\n");
    } else {
        emit_vary_loads(c, vstride, voff[0], 4, "0_");
        emit_vary_interp(c, "vec4", 4, "0_", "vkColor", 2);
    }
    /* depth (24-bit unorm, strict LESS) against the pixel's running value;
     * the lane owns the pixel, so no atomic is needed */
    gf(c, "        if (uDepthFunc > 0) {\n");
    gf(c, "            uint dz = uint(clamp(z, 0.0, 1.0) * 16777215.0);\n");
    gf(c, "            if (dz >= zw) continue;\n");
    gf(c, "            if (uDepthWrite != 0) { zw = dz; zdirty = true; }\n");
    gf(c, "        }\n");
    /* blend against the running fb word (read once, on the first fragment
     * that needs it) and repack through 8 bits per fragment, so the result
     * is the one sequential fb writes would give */
    gf(c, "        vec4 cc = clamp(vkColor, 0.0, 1.0);\n");
    gf(c, "        if (uBlendMode != 0) {\n");
    gf(c, "            if (!cread) { cw = fb[idx]; cread = true; }\n");
    gf(c, "            uint dw = cw;\n");
    gf(c, "            uint dr8, dg8, db8;\n");
    gf(c, "            if (uFbSwizzle == 0) { dr8 = dw & 255u; dg8 = (dw >> 8) & 255u; db8 = (dw >> 16) & 255u; }\n");
    gf(c, "            else                 { db8 = dw & 255u; dg8 = (dw >> 8) & 255u; dr8 = (dw >> 16) & 255u; }\n");
    gf(c, "            float da = float((dw >> 24) & 255u) / 255.0;\n");
    gf(c, "            vec3  dc = vec3(float(dr8), float(dg8), float(db8)) / 255.0;\n");
    gf(c, "            float sa = cc.a;\n");
    gf(c, "            vec3  oc = cc.rgb * sa + dc * (1.0 - sa);\n");
    gf(c, "            float oa = sa + da * (1.0 - sa);\n");
    gf(c, "            cc = clamp(vec4(oc, oa), 0.0, 1.0);\n");
    gf(c, "        }\n");
    gf(c, "        uint r8 = uint(cc.r * 255.0 + 0.5);\n");
    gf(c, "        uint g8 = uint(cc.g * 255.0 + 0.5);\n");
    gf(c, "        uint b8 = uint(cc.b * 255.0 + 0.5);\n");
    gf(c, "        uint a8 = uint(cc.a * 255.0 + 0.5);\n");
    gf(c, "        if (uFbSwizzle == 0) cw = (a8 << 24) | (b8 << 16) | (g8 << 8) | r8;\n");
    gf(c, "        else                 cw = (a8 << 24) | (r8 << 16) | (g8 << 8) | b8;\n");
    gf(c, "        cread = true;\n");
    gf(c, "        cdirty = true;\n");
}

/* ---- pass 2: per-triangle raster kernel --------------------------------- */
static char *gen_raster_kernel(spirv_module *m, const spirv_entry *e,
                               const spirv_geom_layout *L, spirv_geom_layout *Lout,
                               uint32_t flags, char *err, size_t errsz)
{
    gctx c;
    spirv_glsl_info scratch;
    uint32_t first_label, vstride = L->vout_stride;
    char *out = NULL, tag[16];
    int j, fs = (e != NULL), off;
    int cooperative = 0;   /* 1 => one-workgroup-per-triangle (textured FS) */
    int vary_in_loop = 0;  /* 1 => reload triangle inputs inside pixel loop */
    int pixel = (flags & SPIRV_GEOM_PIXEL_OWNED) ? 1 : 0;   /* 1 => one lane per pixel */
    int ordered = (flags & SPIRV_GEOM_ORDERED_PASS) ? 1 : 0;
    int pix_ord = (flags & SPIRV_GEOM_PIXEL_ORDERED) ? 1 : 0;
    int *voff = NULL;      /* per-FS-input vout offset (-1 = zero-fill) */
    const char *sep;

    if (err && errsz) err[0] = '\0';
    memset(&scratch, 0, sizeof(scratch));

    if (fs) {
        if (kern_init(&c, m, e, GM_RASTER, &scratch) != 0) {
            if (err && errsz) snprintf(err, errsz, "fragment entry not found");
            return NULL;
        }
    } else {
        /* no fragment shader: colour = interpolated varying at location 0.  Use
         * a throwaway gctx with no module walk (nothing to emit for a body). */
        memset(&c, 0, sizeof(c));
        c.mode = GM_RASTER; c.info = &scratch;
        c.m = NULL;   /* nothing dereferences it: no body is emitted */
    }
    c.soft_tex = (flags & SPIRV_GEOM_SOFT_TEX) ? 1 : 0;

    gf(&c, "#version 310 es\n");
    /* SSBO blocks 0=fb 1=vout 2=depth; software-sampled textures ride 3+unit
     * on backends without a TMU port (a plain comment elsewhere).  The soft-tex
     * form (SPIRV_GEOM_SOFT_TEX) keeps binding 3 free for the backend's params
     * page and places them at 4+unit instead. */
    gf(&c, c.soft_tex ? "// pglc_tex_base:4\n" : "// pglc_tex_base:3\n");
    /* Tells the machine compiler that the raster grid is the pixel grid, not a
     * triangle grid (a plain comment on backends without that contract). */
    if (pixel)
        gf(&c, SPIRV_GEOM_PIXEL_OWNED_MARK);
    gf(&c, "precision highp float;\nprecision highp int;\nprecision highp sampler2D;\n\n");
    gf(&c, STRUCT_MARK);
    /* The local_size line is emitted AFTER the FS scan below, once c.nsampler
     * tells us which raster shape to build (see the comment there). */

    if (fs) {
        if (kern_scan_globals(&c) != 0) goto done;
        if (!c.has_color) { decl(&c, "fragment shader writes no vec4 colour output"); goto done; }
        if (c.soft_tex && c.nsampler > 0) {
            /* software-sampled textures: unpack an RGBA8 texel word and fetch
             * with nearest (uTexLin==0, truncated like cpu_raster.c) or
             * bilinear clamp-to-edge filtering.  Emitted before the user FS
             * helpers so a sampling helper body can call them too. */
            gf(&c, "vec4 vkUnpack(uint w)\n{\n");
            gf(&c, "    return vec4(float(w & 255u), float((w >> 8) & 255u), float((w >> 16) & 255u), float((w >> 24) & 255u)) / 255.0;\n}\n\n");
            for (j = 0; j < c.nsampler; j++) {
                gf(&c, "vec4 vkSoftSample%d(vec2 uv)\n{\n", j);
                gf(&c, "    int W = uTexW%d, H = uTexH%d;\n", j, j);
                gf(&c, "    if (W <= 0 || H <= 0) return vec4(0.0);\n");
                gf(&c, "    if (uTexLin%d == 0) {\n", j);
                gf(&c, "        int x = clamp(int(floor(uv.x * float(W))), 0, W - 1);\n");
                gf(&c, "        int y = clamp(int(floor(uv.y * float(H))), 0, H - 1);\n");
                gf(&c, "        return vkUnpack(tex%d[y * W + x]);\n", j);
                gf(&c, "    }\n");
                gf(&c, "    float fx = uv.x * float(W) - 0.5;\n");
                gf(&c, "    float fy = uv.y * float(H) - 0.5;\n");
                gf(&c, "    int x0 = int(floor(fx));\n    int y0 = int(floor(fy));\n");
                gf(&c, "    float ax = fx - float(x0);\n    float ay = fy - float(y0);\n");
                gf(&c, "    int xa = clamp(x0, 0, W - 1);\n    int xb = clamp(x0 + 1, 0, W - 1);\n");
                gf(&c, "    int ya = clamp(y0, 0, H - 1);\n    int yb = clamp(y0 + 1, 0, H - 1);\n");
                gf(&c, "    vec4 q00 = vkUnpack(tex%d[ya * W + xa]);\n", j);
                gf(&c, "    vec4 q10 = vkUnpack(tex%d[ya * W + xb]);\n", j);
                gf(&c, "    vec4 q01 = vkUnpack(tex%d[yb * W + xa]);\n", j);
                gf(&c, "    vec4 q11 = vkUnpack(tex%d[yb * W + xb]);\n", j);
                gf(&c, "    return mix(mix(q00, q10, ax), mix(q01, q11, ax), ay);\n}\n\n");
            }
        }
        if (emit_functions(&c) != 0) goto done;
        /* resolve each FS input varying against the VS vout layout */
        voff = (int *)malloc((size_t)(c.nkin ? c.nkin : 1) * sizeof(int));
        if (!voff) { decl(&c, "out of memory"); goto done; }
        for (j = 0; j < c.nkin; j++) {
            uint32_t vc = 0;
            if (c.kin[j].is_struct) {
                int mk;
                for (mk = 0; mk < c.kin[j].nmembers; mk++) {
                    vc = 0;
                    off = find_varying_off(L, c.kin[j].mloc[mk], &vc);
                    if (off >= 0 && c.kin[j].mcomps[mk] > vc) {
                        decl(&c, "fragment input wider than the vertex output");
                        goto done;
                    }
                    c.kin[j].mvoff[mk] = off;
                }
                voff[j] = 0;   /* unused: struct members carry their own offsets */
            } else {
                off = find_varying_off(L, c.kin[j].loc, &vc);
                if (off >= 0 && c.kin[j].comps > vc) {
                    decl(&c, "fragment input wider than the vertex output");
                    goto done;
                }
                voff[j] = off;
            }
        }
        Lout->num_samplers = c.nsampler;
        for (j = 0; j < c.nsampler; j++) {
            Lout->sampler_set[j] = c.sampler_set[j];
            Lout->sampler_binding[j] = c.sampler_binding[j];
        }
        Lout->fs_present = 1;
        /* merge this stage's flattened UBO/push members on top of the xform
         * stage's, de-duplicated by name (a uniform both stages read is emitted
         * once; the backend writes it into each stage's reflected blob region). */
        for (j = 0; j < c.nflat; j++) {
            int dup = 0, t;
            for (t = 0; t < Lout->num_flat; t++)
                if (strcmp(Lout->flat[t].name, c.flat[j].name) == 0) { dup = 1; break; }
            if (dup) continue;
            if (Lout->num_flat >= SPIRV_MAX_FLAT) { decl(&c, "too many UBO/push members"); goto done; }
            Lout->flat[Lout->num_flat++] = c.flat[j];
        }
    } else {
        /* the location-0 varying must exist as a vec4 to serve as the colour */
        uint32_t vc = 0;
        off = find_varying_off(L, 0, &vc);
        if (off < 0 || vc != 4) {
            decl(&c, "no fragment shader and location 0 is not a vec4 varying");
            goto done;
        }
        voff = (int *)malloc(sizeof(int));
        if (!voff) { decl(&c, "out of memory"); goto done; }
        voff[0] = off;
        Lout->fs_present = 0;
    }

    /* Raster work distribution mirrors the GL geom path's v_tpw heuristic
     * (pgl_g3d_shader.c: v_tpw = v_tex ? 0 : 256).  A TEXTURED fragment shader
     * (an FS that samples a texture -- imgui's font atlas) uses the COOPERATIVE
     * one-workgroup-per-triangle shape: all 64 lanes of an 8x8 workgroup tile a
     * single triangle's screen bbox, so a few huge GUI triangles stay parallel
     * instead of each being serialised onto one lane (the ~3.8ms/draw that held
     * vkteapot+imgui at 60fps).  A NON-TEXTURED (gouraud) shader keeps the
     * ONE-LANE-PER-TRIANGLE shape (256 triangles per 16x16 workgroup), which wins
     * for a mesh of thousands of tiny triangles where the CSD's ~3us fixed
     * per-workgroup overhead would otherwise dominate.  geom_tpw is the daemon's
     * cs_geom_tpw: 0 = one workgroup per triangle, 256 = ceil(ntris/256). */
    cooperative = (fs && c.nsampler > 0) && !ordered && !pix_ord;
    /* The soft-texture (Apple9) raster kernel bundles bilinear sampling with
     * the fragment shader in one compute kernel, and the per-triangle inputs
     * (vertex screen positions, 1/w, z and the interpolated varyings) would
     * otherwise sit live in GPRs across the pixel loop and push the kernel
     * past the 64-register file, where the backend spills.  Reload them from
     * vout inside the loop (vout is read-only in this kernel) so the loop
     * carries no attribute state and the kernel compiles spill-free. */
    vary_in_loop = (cooperative || ordered) && c.soft_tex;
    Lout->geom_tpw = cooperative ? 0u : 256u;
    if (pix_ord) {
        /* Apple9 pixel-ordered shape: local 16x16, one lane per pixel, and
         * geom_tpw 0 tells the daemon to launch the pixel grid (geom_kind 7)
         * instead of the triangle grid.  No shared memory or barrier. */
        Lout->geom_tpw = 0u;
        gf(&c, "layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;\n\n");
    } else if (pixel) {
        /* Both shapes above let the triangles of one draw run in parallel and
         * unordered, which is only correct while a pixel's result does not
         * depend on submission order.  The PIXEL-OWNED shape gives every pixel
         * of a 16x16 tile its own lane and resolves the triangles covering it
         * in submission order (see main() below).  The daemon validates the
         * 16x16 grid against geom_tpw 256. */
        Lout->geom_tpw = 256u;
        gf(&c, "layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;\n\n");
    } else if (cooperative)
        gf(&c, "layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;\n\n");
    else
        gf(&c, "layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;\n\n");

    gf(&c, "layout(std430, binding = 0) buffer PglCsFb    { uint  fb[];    };\n");
    gf(&c, "layout(std430, binding = 1) buffer PglCsVout  { float vout[];  };\n");
    gf(&c, "layout(std430, binding = 2) buffer PglCsDepth { uint  depth[]; };\n\n");
    gf(&c, "uniform vec2  uViewportWH;\n");
    gf(&c, "uniform int   uFbStride;\n");
    gf(&c, "uniform int   uTriFirst;\n");
    gf(&c, "uniform int   uTriCount;\n");
    gf(&c, "uniform ivec4 uScissor;\n");
    gf(&c, "uniform int   uDepthFunc;\n");
    gf(&c, "uniform int   uDepthWrite;\n");
    gf(&c, "uniform int   uCullMode;\n");
    gf(&c, "uniform int   uFrontCW;\n");
    gf(&c, "uniform int   uBlendMode;\n");
    gf(&c, "uniform int   uFbSwizzle;\n");
    if (ordered)
        /* daemon-patched selector: 0 = depth prepass, 1 = colour pass */
        gf(&c, "uniform int   uPass;\n");
    gf(&c, "\n");
    if (pixel) {
        /* The daemon may launch only a sub-rectangle of the target; this maps
         * the window-relative global IDs back to framebuffer coordinates. */
        gf(&c, "uniform ivec2 uDispatchOffset;\n");
        /* Per-tile candidate set: bit b of word w is triangle chunk + w*32 + b. */
        gf(&c, "shared uint vkBin[64];\n\n");
    }
    /* edge() in the cpu_raster.c convention: edge(a,b,p) = (b-a)x(p-a). */
    gf(&c, "float edgef(vec2 a, vec2 b, vec2 p)\n{\n");
    gf(&c, "    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);\n}\n\n");
    if (pixel) {
        /* True when the whole rect [lo,hi] lies outside edge a->b of a triangle
         * whose area has sign s: the edge function is linear, so its largest
         * inward value over the rect is at the corner the gradient points to. */
        gf(&c, "bool vkEdgeOut(vec2 a, vec2 b, float s, vec2 lo, vec2 hi)\n{\n");
        gf(&c, "    vec2 d = (b - a) * s;\n");
        gf(&c, "    vec2 q = vec2(d.y < 0.0 ? hi.x : lo.x, d.x > 0.0 ? hi.y : lo.y);\n");
        gf(&c, "    return edgef(a, b, q) * s < 0.0;\n}\n\n");
    }

    /* the user FS body as a function (colour + killed via out params) */
    if (fs) {
        sep = "";
        gf(&c, "void vk_fs(");
        for (j = 0; j < c.nkin; j++) { gf(&c, "%sin %s %s", sep, c.kin[j].tn, c.kin[j].pname); sep = ", "; }
        gf(&c, "%sin vec4 vkFragCoord", sep); sep = ", ";
        gf(&c, "%sin bool vkFrontFacing", sep); sep = ", ";
        gf(&c, "%sout vec4 vkColor", sep); sep = ", ";
        gf(&c, "%sout bool vkKilled", sep);
        gf(&c, ") {\n");
        gf(&c, "    vkColor = vec4(0.0);\n");
        gf(&c, "    vkKilled = false;\n");
        declare_phis(&c, 1);
        first_label = m->insns[c.f->first_block].w[1];
        emit_region(&c, first_label, 0, 1);
        if (c.declined) goto done;
        gf(&c, "}\n\n");
    }

    /* main(): two shapes, chosen above by `cooperative`.
     *   cooperative (textured FS): one 8x8 workgroup per triangle -- tri =
     *     gl_WorkGroupID.x + uTriFirst, and the 64 lanes tile that triangle's
     *     bbox in an 8-strided sweep.
     *   one-lane (gouraud): one 16x16 workgroup covers 256 triangles -- lane L of
     *     workgroup W owns triangle W*256+L and sweeps its bbox serially.
     * In both, the uTriCount guard exits any over-dispatched lane BEFORE it
     * touches an SSBO, and the per-triangle setup + per-pixel math are identical. */
    if (pix_ord) {
        /* PIXEL-ORDERED main() (Apple9, geom_kind 7): the daemon launches the
         * pixel grid (ceil(w/16) x ceil(h/16)), so lane (px,py) owns exactly
         * one framebuffer pixel.  No shared memory/barrier (rejected by the
         * Apple9 compiler): the pixel walks every triangle in submission order,
         * keeping colour and depth in locals, and writes the framebuffer once. */
        gf(&c, "void main() {\n");
        gf(&c, "    int px = int(gl_GlobalInvocationID.x);\n");
        gf(&c, "    int py = int(gl_GlobalInvocationID.y);\n");
        gf(&c, "    vec2 W = uViewportWH;\n");
        gf(&c, "    if (px >= int(W.x) || py >= int(W.y)) return;\n");
        gf(&c, "    if (uScissor.z > 0 && uScissor.w > 0) {\n");
        gf(&c, "        if (px < uScissor.x || py < uScissor.y ||\n");
        gf(&c, "            px >= uScissor.x + uScissor.z || py >= uScissor.y + uScissor.w) return;\n");
        gf(&c, "    }\n");
        gf(&c, "    vec2 P = vec2(float(px) + 0.5, float(py) + 0.5);\n");
        gf(&c, "    int idx = py * uFbStride + px;\n");
        gf(&c, "    uint cw = 0u, zw = 0xffffffffu;\n");
        gf(&c, "    bool cread = false, cdirty = false, zdirty = false;\n");
        gf(&c, "    if (uDepthFunc > 0) zw = depth[idx];\n");
        gf(&c, "    for (int t = 0; t < uTriCount; t++) {\n");
        gf(&c, "        int tri = uTriFirst + t;\n");
        emit_pixel_tri_body(&c, fs, vstride, voff, tag);
        gf(&c, "    }\n");
        gf(&c, "    if (cdirty) fb[idx] = cw;\n");
        gf(&c, "    if (zdirty) depth[idx] = zw;\n");
        gf(&c, "}\n");
        goto done;
    }
    if (pixel) {
        /* PIXEL-OWNED main(): the grid is the pixel grid (one 16x16 workgroup
         * per screen tile of the launch window), so lane (x,y) owns exactly one
         * framebuffer pixel and nothing else ever writes it.  Per 2048-triangle
         * chunk the tile first builds its candidate set -- lane w < 64 tests
         * triangles w*32..w*32+31 against the tile and publishes one bitmask
         * word, so no atomics and no sort are needed and the set is ordered by
         * construction -- then, after the barrier, every pixel walks the set
         * in ascending triangle order with colour and depth held in locals,
         * and writes the framebuffer once at the end.  The coverage, depth and
         * blend math is the per-triangle kernel's, so a draw resolves exactly
         * as if its triangles had been submitted one at a time. */
        gf(&c, "void main() {\n");
        gf(&c, "    int px = int(gl_GlobalInvocationID.x) + uDispatchOffset.x;\n");
        gf(&c, "    int py = int(gl_GlobalInvocationID.y) + uDispatchOffset.y;\n");
        gf(&c, "    int lane = int(gl_LocalInvocationID.y) * 16 + int(gl_LocalInvocationID.x);\n");
        gf(&c, "    vec2 W = uViewportWH;\n");
        /* tile pixel range clamped to the target and the scissor */
        gf(&c, "    int tx0 = int(gl_WorkGroupID.x) * 16 + uDispatchOffset.x;\n");
        gf(&c, "    int ty0 = int(gl_WorkGroupID.y) * 16 + uDispatchOffset.y;\n");
        gf(&c, "    int tx1 = tx0 + 15;\n");
        gf(&c, "    int ty1 = ty0 + 15;\n");
        gf(&c, "    if (tx0 < 0) tx0 = 0;\n");
        gf(&c, "    if (ty0 < 0) ty0 = 0;\n");
        gf(&c, "    if (tx1 > int(W.x) - 1) tx1 = int(W.x) - 1;\n");
        gf(&c, "    if (ty1 > int(W.y) - 1) ty1 = int(W.y) - 1;\n");
        gf(&c, "    if (uScissor.z > 0 && uScissor.w > 0) {\n");
        gf(&c, "        if (tx0 < uScissor.x) tx0 = uScissor.x;\n");
        gf(&c, "        if (ty0 < uScissor.y) ty0 = uScissor.y;\n");
        gf(&c, "        if (tx1 > uScissor.x + uScissor.z - 1) tx1 = uScissor.x + uScissor.z - 1;\n");
        gf(&c, "        if (ty1 > uScissor.y + uScissor.w - 1) ty1 = uScissor.y + uScissor.w - 1;\n");
        gf(&c, "    }\n");
        /* uniform for the workgroup: every lane leaves before any barrier */
        gf(&c, "    if (tx0 > tx1 || ty0 > ty1) return;\n");
        gf(&c, "    bool live = (px >= tx0 && px <= tx1 && py >= ty0 && py <= ty1);\n");
        /* The candidate test widens the tile by a pixel beyond the outermost
         * sample centres, far more than the edge function's rounding error. */
        gf(&c, "    vec2 tlo = vec2(float(tx0) - 1.0, float(ty0) - 1.0);\n");
        gf(&c, "    vec2 thi = vec2(float(tx1) + 2.0, float(ty1) + 2.0);\n");
        gf(&c, "    vec2 P = vec2(float(px) + 0.5, float(py) + 0.5);\n");
        gf(&c, "    int idx = py * uFbStride + px;\n");
        gf(&c, "    uint cw = 0u, zw = 0u;\n");
        gf(&c, "    bool cread = false, cdirty = false, zdirty = false;\n");
        gf(&c, "    if (live && uDepthFunc > 0) zw = depth[idx];\n");
        gf(&c, "    for (int chunk = 0; chunk < uTriCount; chunk += 2048) {\n");
        gf(&c, "    int cn = min(uTriCount - chunk, 2048);\n");
        gf(&c, "    int cbase = uTriFirst + chunk;\n");
        gf(&c, "    if (lane < 64) {\n");
        gf(&c, "        uint mask = 0u;\n");
        gf(&c, "        int tb = lane * 32;\n");
        gf(&c, "        int te = min(tb + 32, cn);\n");
        gf(&c, "        for (int t = tb; t < te; t++) {\n");
        gf(&c, "            int tv = (cbase + t) * 3;\n");
        gf(&c, "            vec2 a = vec2(vout[tv * %u + 0], vout[tv * %u + 1]);\n", vstride, vstride);
        gf(&c, "            vec2 b = vec2(vout[(tv + 1) * %u + 0], vout[(tv + 1) * %u + 1]);\n", vstride, vstride);
        gf(&c, "            vec2 d = vec2(vout[(tv + 2) * %u + 0], vout[(tv + 2) * %u + 1]);\n", vstride, vstride);
        gf(&c, "            if (int(floor(min(a.x, min(b.x, d.x)))) > tx1) continue;\n");
        gf(&c, "            if (int(ceil (max(a.x, max(b.x, d.x)))) < tx0) continue;\n");
        gf(&c, "            if (int(floor(min(a.y, min(b.y, d.y)))) > ty1) continue;\n");
        gf(&c, "            if (int(ceil (max(a.y, max(b.y, d.y)))) < ty0) continue;\n");
        gf(&c, "            float ar = edgef(a, b, d);\n");
        gf(&c, "            if (ar == 0.0) continue;\n");
        gf(&c, "            float sg = (ar > 0.0) ? 1.0 : -1.0;\n");
        gf(&c, "            if (vkEdgeOut(b, d, sg, tlo, thi) || vkEdgeOut(d, a, sg, tlo, thi) ||\n");
        gf(&c, "                vkEdgeOut(a, b, sg, tlo, thi)) continue;\n");
        gf(&c, "            mask |= (1u << uint(t - tb));\n");
        gf(&c, "        }\n");
        gf(&c, "        vkBin[lane] = mask;\n");
        gf(&c, "    }\n");
        gf(&c, "    barrier();\n");
        gf(&c, "    if (live) {\n");
        gf(&c, "    int nword = (cn + 31) / 32;\n");
        gf(&c, "    for (int word = 0; word < nword; word++) {\n");
        gf(&c, "    uint bits = vkBin[word];\n");
        gf(&c, "    int tri = cbase + word * 32 - 1;\n");
        gf(&c, "    while (bits != 0u) {\n");
        gf(&c, "        bool on = ((bits & 1u) != 0u);\n");
        gf(&c, "        bits >>= 1u;\n");
        gf(&c, "        tri++;\n");
        gf(&c, "        if (!on) continue;\n");
        emit_pixel_tri_body(&c, fs, vstride, voff, tag);
        gf(&c, "    }\n");      /* while (bits) */
        gf(&c, "    }\n");      /* for (word)   */
        gf(&c, "    }\n");      /* if (live)    */
        /* the next chunk's publish must not overtake this chunk's readers */
        gf(&c, "    barrier();\n");
        gf(&c, "    }\n");      /* for (chunk)  */
        gf(&c, "    if (cdirty) fb[idx] = cw;\n");
        gf(&c, "    if (zdirty) depth[idx] = zw;\n");
        gf(&c, "}\n");
        goto done;
    }
    gf(&c, "void main() {\n");
    if (cooperative) {
        gf(&c, "    int tri = int(gl_WorkGroupID.x) + uTriFirst;\n");
    } else {
        gf(&c, "    int lane = int(gl_LocalInvocationID.y) * 16 + int(gl_LocalInvocationID.x);\n");
        gf(&c, "    int tri = int(gl_WorkGroupID.x) * 256 + lane + uTriFirst;\n");
    }
    gf(&c, "    if (tri >= uTriFirst + uTriCount) return;\n");
    gf(&c, "    int i0 = tri * 3;\n");
    gf(&c, "    int i1 = i0 + 1;\n");
    gf(&c, "    int i2 = i0 + 2;\n");
    gf(&c, "    float iw0 = vout[i0 * %u + 3], iw1 = vout[i1 * %u + 3], iw2 = vout[i2 * %u + 3];\n",
       vstride, vstride, vstride);
    gf(&c, "    if (iw0 <= 0.0 || iw1 <= 0.0 || iw2 <= 0.0) return;\n");
    gf(&c, "    vec2 s0 = vec2(vout[i0 * %u + 0], vout[i0 * %u + 1]);\n", vstride, vstride);
    gf(&c, "    vec2 s1 = vec2(vout[i1 * %u + 0], vout[i1 * %u + 1]);\n", vstride, vstride);
    gf(&c, "    vec2 s2 = vec2(vout[i2 * %u + 0], vout[i2 * %u + 1]);\n", vstride, vstride);
    if (vary_in_loop) {
        gf(&c, "    float z0, z1, z2;\n");
    } else {
        gf(&c, "    float z0 = vout[i0 * %u + 2], z1 = vout[i1 * %u + 2], z2 = vout[i2 * %u + 2];\n",
           vstride, vstride, vstride);
        /* hoist every interpolated varying's three per-vertex component loads */
        if (fs) {
            for (j = 0; j < c.nkin; j++) {
                if (c.kin[j].is_struct) {
                    int mk;
                    for (mk = 0; mk < c.kin[j].nmembers; mk++) {
                        if (c.kin[j].mvoff[mk] < 0) continue;
                        snprintf(tag, sizeof tag, "%d_%d_", j, mk);
                        emit_vary_loads(&c, vstride, c.kin[j].mvoff[mk], c.kin[j].mcomps[mk], tag);
                    }
                } else if (voff[j] >= 0) {
                    snprintf(tag, sizeof tag, "%d_", j);
                    emit_vary_loads(&c, vstride, voff[j], c.kin[j].comps, tag);
                }
            }
        } else {
            emit_vary_loads(&c, vstride, voff[0], 4, "0_");
        }
    }
    gf(&c, "    float area = edgef(s0, s1, s2);\n");
    gf(&c, "    if (area == 0.0) return;\n");
    gf(&c, "    int front = (area < 0.0) ? 1 : 0;\n");
    gf(&c, "    if (uCullMode == 3) return;\n");
    gf(&c, "    if (uCullMode == 2) { if ((uFrontCW == 1) ? (front == 1) : (front == 0)) return; }\n");
    gf(&c, "    else if (uCullMode == 1) { if ((uFrontCW == 1) ? (front == 0) : (front == 1)) return; }\n");
    gf(&c, "    float inv_area = 1.0 / area;\n");
    gf(&c, "    vec2 W = uViewportWH;\n");
    gf(&c, "    int minx = int(floor(min(s0.x, min(s1.x, s2.x))));\n");
    gf(&c, "    int maxx = int(ceil (max(s0.x, max(s1.x, s2.x))));\n");
    gf(&c, "    int miny = int(floor(min(s0.y, min(s1.y, s2.y))));\n");
    gf(&c, "    int maxy = int(ceil (max(s0.y, max(s1.y, s2.y))));\n");
    gf(&c, "    if (minx < 0) minx = 0;\n");
    gf(&c, "    if (miny < 0) miny = 0;\n");
    gf(&c, "    if (maxx > int(W.x) - 1) maxx = int(W.x) - 1;\n");
    gf(&c, "    if (maxy > int(W.y) - 1) maxy = int(W.y) - 1;\n");
    gf(&c, "    if (uScissor.z > 0 && uScissor.w > 0) {\n");
    gf(&c, "        if (minx < uScissor.x) minx = uScissor.x;\n");
    gf(&c, "        if (miny < uScissor.y) miny = uScissor.y;\n");
    gf(&c, "        if (maxx > uScissor.x + uScissor.z - 1) maxx = uScissor.x + uScissor.z - 1;\n");
    gf(&c, "        if (maxy > uScissor.y + uScissor.w - 1) maxy = uScissor.y + uScissor.w - 1;\n");
    gf(&c, "    }\n");
    gf(&c, "    if (minx > maxx || miny > maxy) return;\n");
    if (cooperative) {
        /* All 64 lanes of this workgroup share the one triangle; stride the bbox
         * by the 8x8 tile so a large triangle is rasterised in parallel. */
        gf(&c, "    int lx = int(gl_LocalInvocationID.x);\n");
        gf(&c, "    int ly = int(gl_LocalInvocationID.y);\n");
        gf(&c, "    for (int py = miny + ly; py <= maxy; py += 8) {\n");
        gf(&c, "    for (int px = minx + lx; px <= maxx; px += 8) {\n");
    } else {
        gf(&c, "    for (int py = miny; py <= maxy; py++) {\n");
        gf(&c, "    for (int px = minx; px <= maxx; px++) {\n");
    }
    gf(&c, "        vec2 P = vec2(float(px) + 0.5, float(py) + 0.5);\n");
    if (vary_in_loop) {
        gf(&c, "        s0 = vec2(vout[i0 * %u + 0], vout[i0 * %u + 1]);\n", vstride, vstride);
        gf(&c, "        s1 = vec2(vout[i1 * %u + 0], vout[i1 * %u + 1]);\n", vstride, vstride);
        gf(&c, "        s2 = vec2(vout[i2 * %u + 0], vout[i2 * %u + 1]);\n", vstride, vstride);
    }
    gf(&c, "        float w0 = edgef(s1, s2, P);\n");
    gf(&c, "        float w1 = edgef(s2, s0, P);\n");
    gf(&c, "        float w2 = edgef(s0, s1, P);\n");
    gf(&c, "        if (area > 0.0) { if (w0 < 0.0 || w1 < 0.0 || w2 < 0.0) continue; }\n");
    gf(&c, "        else            { if (w0 > 0.0 || w1 > 0.0 || w2 > 0.0) continue; }\n");
    if (vary_in_loop)
        gf(&c, "        iw0 = vout[i0 * %u + 3]; iw1 = vout[i1 * %u + 3]; iw2 = vout[i2 * %u + 3];\n",
           vstride, vstride, vstride);
    gf(&c, "        float b0 = w0 * inv_area, b1 = w1 * inv_area, b2 = w2 * inv_area;\n");
    gf(&c, "        float iw = b0 * iw0 + b1 * iw1 + b2 * iw2;\n");
    gf(&c, "        if (iw <= 0.0) continue;\n");
    gf(&c, "        float rw = 1.0 / iw;\n");
    if (vary_in_loop)
        gf(&c, "        z0 = vout[i0 * %u + 2]; z1 = vout[i1 * %u + 2]; z2 = vout[i2 * %u + 2];\n",
           vstride, vstride, vstride);
    gf(&c, "        float z = b0 * z0 + b1 * z1 + b2 * z2;\n");   /* window-linear, matches cpu */
    gf(&c, "        int idx = py * uFbStride + px;\n");
    if (ordered) {
        /* ORDERED_PASS: pass 0 (uPass == 0) is the depth prepass -- it writes
         * the packed (24-bit depth << 8 | 8-bit triangle tie-break) word with
         * atomicMin and exits before any shading or colour write.  Pass 1 only
         * runs fragments whose word equals the stored winner, so each pixel has
         * exactly one colour writer (and the depth buffer is not touched). */
        gf(&c, "        if (uPass == 0) {\n");
        gf(&c, "            if (uDepthFunc > 0) {\n");
        gf(&c, "                uint d = uint(clamp(z, 0.0, 1.0) * 16777215.0);\n");
        gf(&c, "                uint key = (d << 8) | uint(tri & 255);\n");
        gf(&c, "                if (key < depth[idx]) atomicMin(depth[idx], key);\n");
        gf(&c, "            }\n");
        gf(&c, "            continue;\n");
        gf(&c, "        }\n");
        gf(&c, "        if (uDepthFunc > 0) {\n");
        gf(&c, "            uint d = uint(clamp(z, 0.0, 1.0) * 16777215.0);\n");
        gf(&c, "            if (depth[idx] != ((d << 8) | uint(tri & 255))) continue;\n");
        gf(&c, "        }\n");
    }
    if (fs) {
        if (vary_in_loop) {
            /* per-pixel reloads of the interpolated varyings (see vary_in_loop) */
            for (j = 0; j < c.nkin; j++) {
                if (c.kin[j].is_struct) {
                    int mk;
                    for (mk = 0; mk < c.kin[j].nmembers; mk++) {
                        if (c.kin[j].mvoff[mk] < 0) continue;
                        snprintf(tag, sizeof tag, "%d_%d_", j, mk);
                        emit_vary_loads(&c, vstride, c.kin[j].mvoff[mk], c.kin[j].mcomps[mk], tag);
                    }
                } else if (voff[j] >= 0) {
                    snprintf(tag, sizeof tag, "%d_", j);
                    emit_vary_loads(&c, vstride, voff[j], c.kin[j].comps, tag);
                }
            }
        }
        for (j = 0; j < c.nkin; j++) {
            if (c.kin[j].is_struct) {
                int mk;
                for (mk = 0; mk < c.kin[j].nmembers; mk++) {
                    snprintf(tag, sizeof tag, "%d_%d_", j, mk);
                    if (c.kin[j].mvoff[mk] < 0) {
                        gf(&c, "        %s m%d_%d = %s(0.0);\n", c.kin[j].mtn[mk], j, mk, c.kin[j].mtn[mk]);
                    } else {
                        char mt[24];
                        snprintf(mt, sizeof mt, "m%d_%d", j, mk);
                        emit_vary_interp(&c, c.kin[j].mtn[mk], c.kin[j].mcomps[mk], tag, mt, 2);
                    }
                }
                gf(&c, "        %s %s = %s(", c.kin[j].tn, c.kin[j].pname, c.kin[j].tn);
                for (mk = 0; mk < c.kin[j].nmembers; mk++)
                    gf(&c, "%sm%d_%d", mk ? ", " : "", j, mk);
                gf(&c, ");\n");
            } else if (voff[j] < 0) {
                gf(&c, "        %s %s = %s(0.0);\n", c.kin[j].tn, c.kin[j].pname, c.kin[j].tn);
            } else {
                snprintf(tag, sizeof tag, "%d_", j);
                emit_vary_interp(&c, c.kin[j].tn, c.kin[j].comps, tag, c.kin[j].pname, 2);
            }
        }
        gf(&c, "        vec4 vkFragCoord = vec4(float(px) + 0.5, float(py) + 0.5, z, iw);\n");
        gf(&c, "        bool vkFrontFacing = (front != 0);\n");
        gf(&c, "        vec4 vkColor;\n");
        gf(&c, "        bool vkKilled;\n");
        sep = "";
        gf(&c, "        vk_fs(");
        for (j = 0; j < c.nkin; j++) { gf(&c, "%s%s", sep, c.kin[j].pname); sep = ", "; }
        gf(&c, "%svkFragCoord, vkFrontFacing, vkColor, vkKilled);\n", sep);
        gf(&c, "        if (vkKilled) continue;\n");
    } else {
        emit_vary_interp(&c, "vec4", 4, "0_", "vkColor", 2);
    }
    /* depth test (24-bit unorm, atomicMin => LESS; matches cpu write_fragment)
     * -- the ORDERED_PASS kernel already tested/arbitrated depth above */
    if (!ordered) {
        gf(&c, "        if (uDepthFunc > 0) {\n");
        gf(&c, "            uint d = uint(clamp(z, 0.0, 1.0) * 16777215.0);\n");
        gf(&c, "            if (uDepthWrite != 0) {\n");
        gf(&c, "                if (d >= depth[idx]) continue;\n");
        gf(&c, "                uint old = atomicMin(depth[idx], d);\n");
        gf(&c, "                if (d >= old) continue;\n");
        gf(&c, "            } else {\n");
        gf(&c, "                if (d >= depth[idx]) continue;\n");
        gf(&c, "            }\n");
        gf(&c, "        }\n");
    }
    /* pack the colour into the fb word (RGBA8 or BGRA8 memory order).  When
     * uBlendMode != 0, blend against the current fb word first: mode 1 is the
     * canonical SRC_ALPHA/ONE_MINUS_SRC_ALPHA (colour) + ONE/ONE_MINUS_SRC_ALPHA
     * (alpha) combination used by ImGui, matching cpu_raster.c blend_pixel. */
    gf(&c, "        vec4 cc = clamp(vkColor, 0.0, 1.0);\n");
    gf(&c, "        if (uBlendMode != 0) {\n");
    gf(&c, "            uint dw = fb[idx];\n");
    gf(&c, "            uint dr8, dg8, db8;\n");
    gf(&c, "            if (uFbSwizzle == 0) { dr8 = dw & 255u; dg8 = (dw >> 8) & 255u; db8 = (dw >> 16) & 255u; }\n");
    gf(&c, "            else                 { db8 = dw & 255u; dg8 = (dw >> 8) & 255u; dr8 = (dw >> 16) & 255u; }\n");
    gf(&c, "            float da = float((dw >> 24) & 255u) / 255.0;\n");
    gf(&c, "            vec3  dc = vec3(float(dr8), float(dg8), float(db8)) / 255.0;\n");
    gf(&c, "            float sa = cc.a;\n");
    gf(&c, "            vec3  oc = cc.rgb * sa + dc * (1.0 - sa);\n");
    gf(&c, "            float oa = sa + da * (1.0 - sa);\n");
    gf(&c, "            cc = clamp(vec4(oc, oa), 0.0, 1.0);\n");
    gf(&c, "        }\n");
    gf(&c, "        uint r8 = uint(cc.r * 255.0 + 0.5);\n");
    gf(&c, "        uint g8 = uint(cc.g * 255.0 + 0.5);\n");
    gf(&c, "        uint b8 = uint(cc.b * 255.0 + 0.5);\n");
    gf(&c, "        uint a8 = uint(cc.a * 255.0 + 0.5);\n");
    gf(&c, "        if (uFbSwizzle == 0) fb[idx] = (a8 << 24) | (b8 << 16) | (g8 << 8) | r8;\n");
    gf(&c, "        else                 fb[idx] = (a8 << 24) | (r8 << 16) | (g8 << 8) | b8;\n");
    gf(&c, "    }\n");
    gf(&c, "    }\n");
    gf(&c, "}\n");

done:
    free(voff);
    if (c.declined) {
        if (err && errsz) snprintf(err, errsz, "%s", c.err[0] ? c.err : "declined");
        free(c.buf);
        out = NULL;
    } else {
        out = splice_structs(&c);
        if (!out) free(c.buf);
    }
    kern_free(&c);   /* name/is_ptr are NULL on the no-FS path: a safe no-op */
    return out;
}

int spirv_to_geom_kernels(spirv_module *vmod, const spirv_entry *vs,
                          spirv_module *fmod, const spirv_entry *fs,
                          spirv_geom_kernels *out, char *err, size_t errsz)
{
    return spirv_to_geom_kernels_ex(vmod, vs, fmod, fs, 0u, out, err, errsz);
}

int spirv_to_geom_kernels_ex(spirv_module *vmod, const spirv_entry *vs,
                             spirv_module *fmod, const spirv_entry *fs,
                             uint32_t flags,
                             spirv_geom_kernels *out, char *err, size_t errsz)
{
    char ebuf[192];

    if (err && errsz) err[0] = '\0';
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!vmod || !vs) {
        if (err && errsz) snprintf(err, errsz, "missing vertex entry");
        return -1;
    }

    out->xform = gen_xform_kernel(vmod, vs, &out->layout, ebuf, sizeof ebuf);
    if (!out->xform) {
        if (err && errsz) snprintf(err, errsz, "xform: %s", ebuf);
        return -1;
    }
    out->raster = gen_raster_kernel(fmod, fs, &out->layout, &out->layout,
                                    flags, ebuf, sizeof ebuf);
    if (!out->raster) {
        if (err && errsz) snprintf(err, errsz, "raster: %s", ebuf);
        free(out->xform);
        out->xform = NULL;
        return -1;
    }
    return 0;
}

/* ---- fullscreen (pixel-parallel compute) route ----------------------------
 * The portablegl twin of a shadertoy-style full-screen pass.  See
 * spirv_to_glsl.h for the contract; the two halves are
 *   fs_scan_gate()        - is the FS output a pure function of gl_FragCoord.xy?
 *   gen_fullscreen_kernel() - emit the one-invocation-per-pixel kernel. */

/* taint[] values: 1 = a whole gl_FragCoord vec4 value (or a copy of one),
 * FS_COMP_PTR = a pointer to a validated gl_FragCoord.x/.y component.  A
 * component pointer may only be consumed by an OpLoad; anything else (a second
 * access chain, a store through it) is outside the subset and declines. */
#define FS_COMP_PTR 2u

/* Is `id` a plain OpConstant integer whose value is <= maxv?  Proves that an
 * OpAccessChain into gl_FragCoord selects .x or .y and nothing else.  A
 * spec constant, an OpConstantNull or a dynamic index all fail here. */
static int fs_const_index(gctx *c, uint32_t id, uint32_t maxv)
{
    spirv_module *m = c->m;
    spirv_const *k;

    if (id == 0u || id >= m->bound)
        return 0;
    if (m->def_at && m->def_at[id] >= 0 &&
        m->insns[m->def_at[id]].op != OpConstant)
        return 0;
    k = spirv_const_find(m, id);
    if (!k || k->is_null)
        return 0;
    return k->u[0] <= maxv;
}

/* Is `id` the FragCoord variable itself or a value derived from it by a
 * whole-value copy? */
static int fs_tainted(gctx *c, const uint8_t *taint, uint32_t id)
{
    if (id == c->fragcoord_id) return 1;
    return id < c->m->bound && taint[id];
}

/* Latch a decline that NAMES the offending instruction.  A bare "escapes the
 * xy-only subset" is unguessable; the opcode number plus the operand word
 * identifies the construct immediately. */
static int fs_why(gctx *c, const spirv_insn *in, uint32_t k)
{
    char buf[192];
    snprintf(buf, sizeof(buf),
             "gl_FragCoord-derived value consumed by opcode %u operand %u "
             "(module insn %u, %u words)",
             in->op, k, in->index, in->wc);
    decl(c, buf);
    return 1;
}

/* Does `in` consume a FragCoord-derived value in a way the fullscreen kernel
 * cannot reproduce?  Only operand words are inspected; the LITERAL slots of the
 * opcodes that carry them are skipped so a small literal (a storage class, a
 * control mask, an ExtInst number) can never be mistaken for a tainted id --
 * a false positive there would only ever cost a needless decline. */
static int fs_bad_use(gctx *c, const uint8_t *taint, const spirv_insn *in)
{
    const uint32_t *w = in->w;
    uint32_t from = 1, to = in->wc, skip = 0;
    uint32_t k;

    switch (in->op) {
    /* --- cannot consume a FragCoord-derived value at all --- */
    case OpKill: case OpTerminateInvocation: case OpReturn:
    case OpUnreachable: case OpNop: case OpFunctionEnd:
        return 0;

    /* --- has a result type/id: operands start at w[3] --- */
    case OpCompositeExtract:    /* w[3] composite, w[4..] literal indices     */
    case OpCompositeInsert:     /* w[3] object, w[4] composite, w[5..] literals */
    case OpVectorShuffle:       /* w[3]/w[4] vectors, w[5..] literal selectors */
    case OpLoad:                /* w[3] pointer, w[4] optional literal mask    */
    case OpArrayLength:         /* w[3] base, w[4] literal member index        */
        from = 3;
        break;
    case OpExtInst:             /* w[3] set, w[4] literal ext opcode, w[5..] ids */
        from = 3; skip = 4;
        break;
    case OpImageSampleImplicitLod: case OpImageSampleExplicitLod:
    case OpImageRead:           /* w[3] image, w[4] coord, w[5] literal mask */
        from = 3; skip = 5;
        break;
    case OpVariable:            /* w[1] type, w[2] result, w[3] literal storage */
    case OpFunction:            /* w[1] type, w[2] result, w[3] literal control */
        from = 1; skip = 3;
        break;

    /* --- no result type/id --- */
    case OpStore:               /* w[1] pointer, w[2] object, w[3] literal mask */
        from = 1; skip = 3;
        break;
    case OpImageWrite:          /* NO result: w[1] image, w[2] coord, w[3] texel,
                                 * w[4] literal image-operands mask, w[5..] ids */
        from = 1; skip = 4;
        break;
    case OpBranchConditional:   /* w[1] cond, w[2]/w[3] labels, w[4..] weights */
        from = 1; to = 4;
        break;
    case OpSelectionMerge:      /* w[1] merge block, w[2] literal control mask */
        from = 1; to = 2;
        break;
    case OpLoopMerge:           /* w[1] merge, w[2] continue, w[3] literal mask */
        from = 1; to = 3;
        break;
    case OpSwitch:              /* w[1] selector, w[2] default, (literal,label) pairs */
        from = 1; to = 3;
        break;
    default:
        break;                  /* scan every operand word */
    }

    for (k = from; k < to && k < in->wc; k++) {
        if (k == skip)
            continue;
        if (fs_tainted(c, taint, w[k]))
            return fs_why(c, in, k);
    }
    /* OpSwitch targets sit at EVEN indices from 4 (literal, label pairs). */
    if (in->op == OpSwitch)
        for (k = 4; k < in->wc; k += 2)
            if (fs_tainted(c, taint, w[k]))
                return fs_why(c, in, k);
    return 0;
}

/* Structural half of the fullscreen gate.  Runs after kern_scan_globals, so
 * c->fragcoord_id is known and the interface has been classified.  Returns 0
 * when the FS output is a pure function of gl_FragCoord.xy plus uniforms and
 * sampled textures, -1 (with c->err set) otherwise. */
static int fs_scan_gate(gctx *c)
{
    spirv_module *m = c->m;
    uint8_t *taint;
    uint32_t i, k, first_func;
    int bad = 0;

    if (!c->has_color)     { decl(c, "fragment shader writes no vec4 colour output"); return -1; }
    if (!c->has_fragcoord) { decl(c, "fragment shader does not read gl_FragCoord"); return -1; }
    if (c->has_frontfacing){ decl(c, "fragment shader reads gl_FrontFacing"); return -1; }
    if (c->nkin != 0)      { decl(c, "fragment shader has input varyings"); return -1; }

    taint = (uint8_t *)calloc(m->bound ? m->bound : 1, 1);
    if (!taint) { decl(c, "out of memory"); return -1; }

    /* Declarations before the first function cannot reference a value defined
     * inside one, so the scan starts at OpFunction. */
    first_func = m->nfuncs ? m->funcs[0].start : m->ninsns;
    for (i = first_func; i < m->ninsns && !bad; i++) {
        const spirv_insn *in = &m->insns[i];
        const uint32_t *w = in->w;
        switch (in->op) {
        case OpKill: case OpTerminateInvocation:
            bad = 1; decl(c, "fragment shader discards (fullscreen kernel cannot)");
            break;
        case OpLoad:
            if (w[3] == c->fragcoord_id) {
                if (w[2] < m->bound) taint[w[2]] = 1;   /* whole vec4 value */
                break;
            }
            if (w[3] < m->bound && taint[w[3]] == FS_COMP_PTR) {
                /* loading through a validated gl_FragCoord.x/.y component
                 * pointer yields a plain float, already inside the subset, so
                 * the result is deliberately left untainted. */
                break;
            }
            if (fs_bad_use(c, taint, in)) bad = 1;
            break;
        case OpAccessChain: case OpInBoundsAccessChain:
            if (w[3] != c->fragcoord_id) {
                /* a chain rooted anywhere else -- including one rooted at a
                 * FragCoord component pointer -- is an ordinary consumer */
                if (fs_bad_use(c, taint, in)) bad = 1;
                break;
            }
            /* glslang reads gl_FragCoord.x / .y through a COMPONENT POINTER
             * (OpAccessChain + OpLoad of a float) rather than OpLoad-of-vec4 +
             * OpCompositeExtract, so this is the NORMAL shape and must be
             * allowed -- but only for a single CONSTANT index selecting .x or
             * .y.  The result is marked FS_COMP_PTR so that only an OpLoad may
             * consume it. */
            if (in->wc != 5u || !fs_const_index(c, w[4], 1u)) {
                bad = 1;
                decl(c, "gl_FragCoord component beyond .xy is read");
            } else if (w[2] < m->bound) {
                taint[w[2]] = FS_COMP_PTR;
            }
            break;
        case OpCopyObject:
            if (w[3] == c->fragcoord_id) {
                if (w[2] < m->bound) taint[w[2]] = 1;
            } else if (w[3] < m->bound && taint[w[3]] && w[2] < m->bound) {
                /* carry the CLASS (whole vec4 value vs component pointer), not
                 * just "tainted", so a copied component pointer stays loadable */
                taint[w[2]] = taint[w[3]];
            }
            break;
        case OpCompositeExtract:
            if (!fs_tainted(c, taint, w[3])) break;
            /* exactly one literal index, and it must select .x or .y */
            if (in->wc != 5u || w[4] > 1u) {
                bad = 1; decl(c, "gl_FragCoord component beyond .xy is read");
            }
            break;
        case OpVectorShuffle: {
            spirv_type *t3 = spirv_type_find(m, id_type(c, w[3]));
            spirv_type *t4 = spirv_type_find(m, id_type(c, w[4]));
            uint32_t n0 = t3 ? t3->comps : 0, n1 = t4 ? t4->comps : 0;
            int h3 = fs_tainted(c, taint, w[3]) ? 1 : 0;
            int h4 = fs_tainted(c, taint, w[4]) ? 1 : 0;
            if (!h3 && !h4) break;
            if (!n0 || !n1) { bad = 1; decl(c, "shuffle of a non-vector"); break; }
            for (k = 5; k < in->wc && !bad; k++) {
                uint32_t s = w[k];
                if (s < n0) { if (h3 && s > 1u) bad = 1; }
                else        { if (h4 && (s - n0) > 1u) bad = 1; }
            }
            if (bad) decl(c, "gl_FragCoord component beyond .xy is read");
            break;
        }
        default:
            if (fs_bad_use(c, taint, in)) bad = 1;
            break;
        }
    }
    free(taint);
    if (bad && !c->declined) decl(c, "gl_FragCoord escapes the xy-only subset");
    return bad ? -1 : 0;
}

/* Emit the one-invocation-per-pixel kernel for a fragment entry the gate above
 * accepted.  Mirrors gen_raster_kernel's harness, minus every per-triangle
 * concern (no vout / depth SSBO, no edge tests, no barycentrics). */
static char *gen_fullscreen_kernel(spirv_module *m, const spirv_entry *e,
                                   spirv_geom_layout *Lout,
                                   char *err, size_t errsz)
{
    gctx c;
    spirv_glsl_info scratch;
    uint32_t first_label;
    char *out = NULL;
    int j;

    if (err && errsz) err[0] = '\0';
    memset(&scratch, 0, sizeof(scratch));
    if (kern_init(&c, m, e, GM_RASTER, &scratch) != 0) {
        if (err && errsz) snprintf(err, errsz, "fragment entry not found");
        return NULL;
    }

    gf(&c, "#version 310 es\n");
    /* SSBO block 0 = the framebuffer; the daemon binds nothing else for a
     * fullscreen (is_geom == 0) program and declines a second UAV. */
    gf(&c, "// pglc_tex_base:1\n");
    gf(&c, "precision highp float;\nprecision highp int;\nprecision highp sampler2D;\n\n");
    gf(&c, STRUCT_MARK);
    /* 32x8 is portablegl's fullscreen compute shape (pglcompiler_frontend.cpp
     * s_cs_local_x/y) and the one the Adreno daemon's grid derivation
     * (ceil(fb_w/local_x) x ceil(fb_h/local_y)) is proven with on this silicon. */
    gf(&c, "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;\n\n");

    if (kern_scan_globals(&c) != 0) goto done;
    if (fs_scan_gate(&c) != 0) goto done;
    if (emit_functions(&c) != 0) goto done;

    Lout->num_samplers = c.nsampler;
    for (j = 0; j < c.nsampler; j++) {
        Lout->sampler_set[j] = c.sampler_set[j];
        Lout->sampler_binding[j] = c.sampler_binding[j];
    }
    Lout->fs_present = 1;
    Lout->fs_route   = 1;
    Lout->num_flat   = c.nflat;
    memcpy(Lout->flat, c.flat, sizeof(c.flat[0]) * (size_t)c.nflat);

    gf(&c, "layout(std430, binding = 0) buffer PglCsFb { uint fb[]; };\n\n");
    gf(&c, "uniform vec2 uViewportWH;\n");
    gf(&c, "uniform int  uFbStride;\n");
    gf(&c, "uniform int  uFbSwizzle;\n\n");

    /* the user FS body: FragCoord in, colour out.  The gate guarantees there are
     * no varyings and no gl_FrontFacing to inject. */
    gf(&c, "void vk_fs(in vec4 vkFragCoord, out vec4 vkColor, out bool vkKilled) {\n");
    gf(&c, "    vkColor = vec4(0.0);\n");
    gf(&c, "    vkKilled = false;\n");
    declare_phis(&c, 1);
    first_label = m->insns[c.f->first_block].w[1];
    emit_region(&c, first_label, 0, 1);
    if (c.declined) goto done;
    gf(&c, "}\n\n");

    /* main(): one invocation per framebuffer pixel.  Vulkan's gl_FragCoord is
     * top-down framebuffer space at +0.5 pixel centres, exactly what the raster
     * kernel injects (vec4(float(px) + 0.5, float(py) + 0.5, z, iw)); .z / .w
     * are constants because fs_scan_gate proved the FS never reads them.  The
     * fb word packing is byte-for-byte the raster kernel's. */
    gf(&c, "void main() {\n");
    gf(&c, "    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);\n");
    gf(&c, "    if (gid.x >= int(uViewportWH.x) || gid.y >= int(uViewportWH.y)) return;\n");
    gf(&c, "    vec4 vkFragCoord = vec4(float(gid.x) + 0.5, float(gid.y) + 0.5, 0.0, 1.0);\n");
    gf(&c, "    vec4 vkColor;\n");
    gf(&c, "    bool vkKilled;\n");
    gf(&c, "    vk_fs(vkFragCoord, vkColor, vkKilled);\n");
    gf(&c, "    if (vkKilled) return;\n");
    gf(&c, "    int idx = gid.y * uFbStride + gid.x;\n");
    gf(&c, "    vec4 cc = clamp(vkColor, 0.0, 1.0);\n");
    gf(&c, "    uint r8 = uint(cc.r * 255.0 + 0.5);\n");
    gf(&c, "    uint g8 = uint(cc.g * 255.0 + 0.5);\n");
    gf(&c, "    uint b8 = uint(cc.b * 255.0 + 0.5);\n");
    gf(&c, "    uint a8 = uint(cc.a * 255.0 + 0.5);\n");
    gf(&c, "    if (uFbSwizzle == 0) fb[idx] = (a8 << 24) | (b8 << 16) | (g8 << 8) | r8;\n");
    gf(&c, "    else                 fb[idx] = (a8 << 24) | (r8 << 16) | (g8 << 8) | b8;\n");
    gf(&c, "}\n");

done:
    if (c.declined) {
        if (err && errsz) snprintf(err, errsz, "%s", c.err[0] ? c.err : "declined");
        free(c.buf);
        out = NULL;
    } else {
        out = splice_structs(&c);
        if (!out) free(c.buf);
    }
    kern_free(&c);
    return out;
}

int spirv_fullscreen_gate(spirv_module *fmod, const spirv_entry *fs,
                          char *err, size_t errsz)
{
    gctx c;
    spirv_glsl_info scratch;
    int rc = -1;

    if (err && errsz) err[0] = '\0';
    if (!fmod || !fs) {
        if (err && errsz) snprintf(err, errsz, "missing fragment entry");
        return -1;
    }
    memset(&scratch, 0, sizeof(scratch));
    if (kern_init(&c, fmod, fs, GM_RASTER, &scratch) != 0) {
        if (err && errsz) snprintf(err, errsz, "fragment entry not found");
        return -1;
    }
    if (kern_scan_globals(&c) == 0 && fs_scan_gate(&c) == 0)
        rc = 0;
    else if (err && errsz)
        snprintf(err, errsz, "%s", c.err[0] ? c.err : "declined");
    free(c.buf);
    kern_free(&c);
    return rc;
}

int spirv_to_fullscreen_kernel(spirv_module *fmod, const spirv_entry *fs,
                               spirv_geom_layout *Lout, char **out_src,
                               char *err, size_t errsz)
{
    char *src;

    if (out_src) *out_src = NULL;
    if (!Lout || !out_src) return -1;
    memset(Lout, 0, sizeof(*Lout));
    src = gen_fullscreen_kernel(fmod, fs, Lout, err, errsz);
    if (!src) {
        memset(Lout, 0, sizeof(*Lout));
        return -1;
    }
    *out_src = src;
    return 0;
}
