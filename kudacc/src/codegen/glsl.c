/*
 * glsl.c - kudacc CUDA -> GLSL ES 3.10 compute code generator.  Ported from the
 * OpenCL clc_to_glsl.c emission patterns, extended for the CUDA subset the
 * projects/kuda/libs/kuda/ops kernels use.  See glsl.h / kmeta.h.
 *
 * Lowering model
 * --------------
 *  - identifiers: scalar kernel params become default-block uniforms "p<ord>"
 *    (the Adreno/nv reflection matches them by name); every local symbol is
 *    renamed "s<sym>" (collision-free, never a GLSL reserved word).
 *  - pointers: a CUDA pointer lowers to a uint BYTE OFFSET into one std430
 *    SSBO.  Each pointer expression carries a statically-known binding (the
 *    root kernel param's SSBO) plus a dynamic byte offset.  Pointer arithmetic
 *    scales the index by sizeof(pointee); pointer casts keep the byte offset
 *    and change the pointee width.  uint8/uint16 buffers are declared as uint
 *    SSBOs and read with byte/halfword extraction.
 *  - pointer->integer casts ((uintptr_t)p) emit 0: the ops kernels only use
 *    them for 16-byte alignment probes, and every KUDA buffer is 16-byte
 *    aligned, so the fast (vector) path is always taken.
 *  - pointer truth tests (if (p), p != NULL) lower to u_null_mask bits: one
 *    bit per SSBO binding, set by the launcher for null arguments (the byte
 *    offset model carries no address, so nullness cannot come from the
 *    offset itself).
 *  - __shared__ arrays become GLSL `shared` globals; blockDim lowers to
 *    injected uniforms u_bdimx/y/z (runtime block size), threadIdx to
 *    gl_LocalInvocationID, blockIdx to gl_WorkGroupID, gridDim to u_gdimx/y/z.
 *  - unions used as bitcasts lower to a single uint variable with
 *    uintBitsToFloat / floatBitsToUint on field access.
 *  - 64-bit integer types (size_t/long/ulong) lower to 32-bit int/uint.
 *  - __device__ helpers are inlined (single trailing return) and warp shuffles
 *    are emulated through shared memory (see the inlining/shuffle sections).
 *
 * mesa-strictness invariants carried from clc_to_glsl.c: never append `!= 0`
 * to an expression that already emits a GLSL bool; builtin wrap templates
 * derive their paren counts (fma -> ((a)*(b)+(c))).
 */
#include "glsl.h"
#include "../kfe/kfe_builtins.h"
#include "../kmeta_contract.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LOCAL_SIZE_DEFAULT_X 128
/* Warp-shuffle emulation exchanges through `shared float shfl[]`, indexed by
 * the local invocation id.  blockDim is a runtime value (cb0[0x00]), so the
 * scratch must cover the largest legal block, not the baked local_size_x. */
#define SHFL_SCRATCH_MAX 1024
#define MAX_SHARED 32

/* control-flow uniformity levels: shuffle emulation exchanges through
 * work-group barriers, so an exchange is only legal where every invocation
 * reaches it.  Warp-uniform ifs containing a shuffle are if-converted. */
#define UNIF_DIV  0   /* lane-divergent                          */
#define UNIF_WARP 1   /* constant within each 32-lane warp       */
#define UNIF_WG   2   /* constant across the whole work group    */

/* ---- emit context -------------------------------------------------------- */
typedef struct {
    char         *buf;
    size_t        len, cap;
    int           declined;
    char          err[256];
    int           narrow;   /* bit0: 64-bit int narrowed, bit1: double narrowed */
    int           shfl_drop; /* bit0: runtime shuffle mask, bit1: runtime width */
    int           div_shfl;  /* shuffle emitted inside lane-divergent flow */

    kfe_program  *prog;
    kfe_function *fn;
    struct kmeta_kernel *meta;

    int           sym_binding[KFE_MAX_SYMS];  /* pointer sym -> SSBO binding   */
    int           sym_shref[KFE_MAX_SYMS];    /* pointer sym -> shared sym/-1  */
    int           sym_alias[KFE_MAX_SYMS];    /* ptr param -> caller local/-1  */
    int           sym_isnull[KFE_MAX_SYMS];   /* ptr sym bound to NULL const   */
    kfe_expr     *sym_pinit[KFE_MAX_SYMS];    /* ptr sym -> initializer expr   */
    kfe_expr     *sym_vinit[KFE_MAX_SYMS];    /* inlined scalar param -> arg expr
                                               * (alignment analysis only; never
                                               * follows reassignment)          */
    /* runtime-varying pointer binding: a pointer reassigned to different SSBOs
     * (e.g. fused GEMV's y = y0/y1/y2) needs a runtime selector, not the last
     * binding seen.  blist holds the candidate bindings in assignment order. */
    int           sym_blist[KFE_MAX_SYMS][8];
    int           sym_nbl[KFE_MAX_SYMS];
    int           sym_bsel[KFE_MAX_SYMS];     /* selector temp sym, -1 if none */
    const char   *rd_guard;                 /* read-arm guard condition */
    int           no_dispatch;                /* suppress read-binding dispatch recursion */
    int           no_wdispatch;               /* suppress store-binding dispatch recursion */
    int           fbind[KFE_MAX_SYMS][8];     /* struct ptr field -> SSBO binding */
    kfe_struct   * structs[16];               /* GLSL struct defs to emit */
    int           nstructs;
    int           ssbo_elem[KMETA_MAX_SSBO];  /* binding -> KMETA_ELEM_*       */
    int           local_size[3];
    int           grid_dim_present;
    int           block_dim_present;
    int           null_mask_present;
    int           uses_shuffle;
    int           shfl_scratch;   /* shared float shfl[SHFL_SCRATCH_MAX] emitted */
    int           nifguard;       /* enclosing non-uniform if depth (shuffle) */
    int           sym_unif[KFE_MAX_SYMS];   /* symbol -> UNIF_* level         */
    int           sym_tidx[KFE_MAX_SYMS];   /* symbol aliases threadIdx.x     */
    int           pred_sym;       /* active if-conversion predicate (-1 none) */
    int           next_tmp;
    int           cur_ind;        /* indent of the statement being emitted    */
    int           inline_depth;   /* device-inlining recursion guard          */
    /* statement-level hoisted byte address for the next pointer read */
    const char   *ba_override;
    int           wi_override;   /* ba_override temp is a word index, not bytes */

    /* shared arrays collected in a pre-pass: symbol -> shared global name */
    int           shared_sym[MAX_SHARED];
    int           shared_len[MAX_SHARED];
    kfe_type      shared_type[MAX_SHARED];
    int           nshared;
    /* shared arrays declared inside __device__ callees, pre-registered with
     * a kernel-level symbol so the prologue emits them; the inliner remaps
     * the callee's original symbol to this kernel symbol */
    struct { kfe_function *fn; int sym; int ksym; } dev_shared[64];
    int           ndev_shared;
    int           uses_byte_perm;
    int           dp4a_mask;      /* bit0:ss, bit1:uu, bit2:su, bit3:pack_b4 */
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

/* ---- type helpers -------------------------------------------------------- */
static int is_float_base(kfe_base b)
{
    return b == KFE_FLOAT || b == KFE_DOUBLE || b == KFE_HALF;
}
static int is_float_t(kfe_type t) { return is_float_base(t.base); }

/* Set per target by the driver before each codegen run: a target whose backend
 * has native fp64 carries `double` end to end, the rest keep the declared
 * narrowing to float. */
static int s_fp64;        /* effective for the kernel being emitted */
static int s_fp64_target; /* the target's backend capability */
/* prmt is a custom intrinsic only the NV backend lowers; ir3 traps on it
 * ("Unhandled intrinsic type: prmt") rather than declining, so a target
 * without it must decline the kernel here. */
static int s_prmt = 1;
void kudacc_glsl_set_prmt(int on) { s_prmt = on ? 1 : 0; }

/* IR3 vectorizes word indices; NV combines byte offsets into wide loads. */
static int s_word_index = 1;
void kudacc_glsl_set_word_index(int on) { s_word_index = on; }

/* Map to the GLSL value type name.  64-bit types are narrowed to 32 bits
 * because no int64/fp64 lowering path exists yet (kcaps compiler=0).  The
 * narrowing is recorded in c->narrow and reported per kernel, so it is an
 * explicit declared decision rather than a silent width change. */
static int tname(gctx *c, const kfe_type *t, char *out, size_t n)
{
    int v = t->vec;
    const char *s1, *sn;
    if (t->pointer) return decl(c, "pointer used as a value");
    if (v < 1 || v > 4) return decl(c, "unsupported vector width (1/2/3/4)");
    switch (t->base) {
    case KFE_LONG: case KFE_ULONG: case KFE_SIZE_T: case KFE_PTRDIFF_T:
        c->narrow |= 1;
        break;
    case KFE_DOUBLE:
        if (!s_fp64) c->narrow |= 2;
        break;
    default: break;
    }
    switch (t->base) {
    case KFE_DOUBLE:
        if (s_fp64) { s1 = "double"; sn = "dvec"; break; }
        /* fall through: narrowed target */
    case KFE_FLOAT: case KFE_HALF:
        s1 = "float"; sn = "vec"; break;
    case KFE_INT: case KFE_LONG: case KFE_SHORT: case KFE_CHAR:
    case KFE_PTRDIFF_T:
        s1 = "int"; sn = "ivec"; break;
    case KFE_UINT: case KFE_ULONG: case KFE_USHORT: case KFE_UCHAR:
    case KFE_SIZE_T: case KFE_BOOL:
        s1 = "uint"; sn = "uvec"; break;
    case KFE_STRUCT:
        if (!t->str || t->str->is_union || !t->str->name)
            return decl(c, "unsupported aggregate type");
        {
            int i, found = 0;
            for (i = 0; i < c->nstructs; i++)
                if (c->structs[i] == t->str) { found = 1; break; }
            if (!found && c->nstructs < 16) c->structs[c->nstructs++] = t->str;
            snprintf(out, n, "S%s", t->str->name);
            return 0;
        }
    default:
        return decl(c, "unsupported scalar type");
    }
    /* bool scalars stay bool so conditions work; bool vectors are not used */
    if (t->base == KFE_BOOL && v == 1) { snprintf(out, n, "bool"); return 0; }
    if (v == 1) snprintf(out, n, "%s", s1);
    else        snprintf(out, n, "%s%d", sn, v);
    return 0;
}

static void fcast_name(int vec, char *out, size_t n)
{
    if (vec <= 1) snprintf(out, n, "float");
    else          snprintf(out, n, "vec%d", vec);
}

/* Size in bytes of a pointee/value type, using the same target ABI widths as
 * kfe_type_size so frontend frame layout and codegen strides cannot diverge.
 * 64-bit types are declined by tname before any shader is emitted. */
static int type_bytes(const kfe_type *t)
{
    int sz;
    switch (t->base) {
    case KFE_CHAR: case KFE_UCHAR: case KFE_BOOL: sz = 1; break;
    case KFE_SHORT: case KFE_USHORT: case KFE_HALF: sz = 2; break;
    case KFE_FLOAT: case KFE_INT: case KFE_UINT: sz = 4; break;
    case KFE_LONG: case KFE_ULONG: sz = (int)KMETA_INT64_BYTES; break;
    case KFE_SIZE_T: case KFE_PTRDIFF_T: sz = (int)KMETA_SIZE_T_BYTES; break;
    case KFE_DOUBLE: sz = (int)KMETA_FP64_BYTES; break;
    default: sz = 4; break;
    }
    return sz * (t->vec > 0 ? t->vec : 1);
}

/* KMETA_ELEM_* for a buffer pointee base */
static int elem_kind(kfe_base b, int vec)
{
    if (vec == 4 && b == KFE_FLOAT) return KMETA_ELEM_FLOAT4;
    switch (b) {
    case KFE_FLOAT: case KFE_DOUBLE: case KFE_HALF: return KMETA_ELEM_FLOAT;
    case KFE_INT: case KFE_LONG:
    case KFE_PTRDIFF_T:
        return KMETA_ELEM_INT;
    case KFE_CHAR: case KFE_UCHAR: return KMETA_ELEM_UINT8;
    case KFE_SHORT: case KFE_USHORT: return KMETA_ELEM_UINT16;
    default: return KMETA_ELEM_UINT;
    }
}

/* storage bytes of the GLSL type tname emits: sub-32-bit CUDA types widen to
 * 32-bit int/uint/float scalars, so a shared array of unsigned char occupies
 * 4 bytes per element in the backend, not 1 */
static uint32_t glsl_shared_bytes(const kfe_type *t)
{
    int v = t->vec > 0 ? t->vec : 1;
    if (t->base == KFE_BOOL && v == 1) return 1u;
    if (t->base == KFE_DOUBLE && s_fp64) return 8u * (uint32_t)v;
    return 4u * (uint32_t)v;
}

/* GLSL SSBO element declaration name for a binding's element kind */
static const char *ssbo_elem_name(int kind)
{
    switch (kind) {
    case KMETA_ELEM_FLOAT: case KMETA_ELEM_FLOAT4: return "float";
    case KMETA_ELEM_INT:   return "int";
    default:               return "uint";   /* uint / uint8 / uint16 buffers */
    }
}

/* ---- literals ------------------------------------------------------------ */
/* full precision plus the ES fp64 literal suffix: a float literal wrapped in
 * double() would round through 24 bits first */
static void edoublelit(gctx *c, double d)
{
    char tmp[64];
    snprintf(tmp, sizeof(tmp), "%.17g", d);
    if (!strchr(tmp, '.') && !strchr(tmp, 'e') && !strchr(tmp, 'E') &&
        !strchr(tmp, 'n') && !strchr(tmp, 'i'))
        snprintf(tmp + strlen(tmp), sizeof(tmp) - strlen(tmp), ".0");
    gf(c, "%slf", tmp);
}

static void efloatlit(gctx *c, double d)
{
    char tmp[64];
    snprintf(tmp, sizeof(tmp), "%.10g", d);
    if (!strchr(tmp, '.') && !strchr(tmp, 'e') && !strchr(tmp, 'E') &&
        !strchr(tmp, 'n') && !strchr(tmp, 'i'))
        snprintf(tmp + strlen(tmp), sizeof(tmp) - strlen(tmp), ".0");
    gf(c, "%s", tmp);
}
static void eintlit(gctx *c, kfe_expr *e)
{
    long long v = e->li;
    int ub = (e->type.base == KFE_UINT || e->type.base == KFE_ULONG ||
              e->type.base == KFE_SIZE_T || e->type.base == KFE_USHORT ||
              e->type.base == KFE_UCHAR);
    if (ub && v >= 0) gf(c, "%lluu", v);
    else              gf(c, "%lld", v);
}

/* ---- forward decls ------------------------------------------------------- */
static int eexpr(gctx *c, kfe_expr *e);
static int estmt(gctx *c, kfe_stmt *s, int ind);
static int econd(gctx *c, kfe_expr *e);
static int emit_ptr(gctx *c, kfe_expr *e);
static int ptr_binding(gctx *c, kfe_expr *e);
static int ptr_shref(gctx *c, kfe_expr *e);
static const char *assign_op(kfe_op op);
static int hoist_stmt(gctx *c, kfe_stmt *s);
static int expr_unif(gctx *c, kfe_expr *e);
static int eexpr_as(gctx *c, const kfe_type *dst, kfe_expr *e);
static int estmt_ifconv(gctx *c, kfe_stmt *s, int ind);
static int pred_stmt(gctx *c, kfe_stmt *s, int ind, int *handled);

/* GLSL scalar value kinds; CUDA's implicit int<->uint<->float conversions do
 * not exist in GLSL ES, so binary operands are coerced explicitly (see
  * eexpr_kind / the value-kind cast section below). */
#define VK_BOOL  1
#define VK_INT   2
#define VK_UINT  4
#define VK_FLOAT 8
#define VK_DOUBLE 16
/* Set per target by the driver before each codegen run: a target whose backend
 * has native fp64 carries `double` end to end, the rest keep the declared
 * narrowing to float. */
void kudacc_glsl_set_fp64(int on) { s_fp64_target = on ? 1 : 0; s_fp64 = s_fp64_target; }
static int base_vkind(kfe_base b);
static int glsl_vkind(gctx *c, kfe_expr *e);
static int eexpr_kind(gctx *c, kfe_expr *e, int kind);
static int ternary_kind(gctx *c, kfe_expr *e);
static int stmt_flow_flags(kfe_program *p, kfe_stmt *s, int depth, int flags);
static int stmt_div_taint(kfe_program *p, kfe_stmt *s, int depth);

/* ---- symbol naming ------------------------------------------------------- */
static int is_param(gctx *c, int sym) { return sym < c->fn->nparams; }

static int shared_index(gctx *c, int sym)
{
    int i;
    for (i = 0; i < c->nshared; i++)
        if (c->shared_sym[i] == sym) return i;
    return -1;
}

/* append a fresh local symbol to the kernel's table (hoisted temps, inlined
 * callee locals).  Returns the slot, or -1 when the table is full. */
static int new_tmp_sym(gctx *c, kfe_type t)
{

    kfe_symbol *s;
    int idx;
    char nm[24];
    if (c->fn->nsyms >= KFE_MAX_SYMS) return -1;
    idx = c->fn->nsyms++;
    s = &c->fn->syms[idx];
    memset(s, 0, sizeof(*s));
    snprintf(nm, sizeof nm, "tmp%d", idx);
    s->name = strdup(nm);
    s->type = t;
    s->param_index = -1;
    if (idx < KFE_MAX_SYMS) {
        c->sym_binding[idx] = -1; c->sym_shref[idx] = -1; c->sym_isnull[idx] = 0;
        c->sym_pinit[idx] = NULL;
        c->sym_vinit[idx] = NULL;
        c->sym_nbl[idx] = 0; c->sym_bsel[idx] = -1;
        { int q; for (q = 0; q < 8; q++) c->fbind[idx][q] = -1; }
        c->sym_alias[idx] = -1;
        c->sym_unif[idx] = UNIF_DIV; c->sym_tidx[idx] = 0;
    }
    return idx;
}

/* GLSL name for a value (non-pointer) symbol reference */
static void sym_name(gctx *c, kfe_expr *e, char *out, size_t n)
{
    int si = shared_index(c, e->sym);
    if (si >= 0)               snprintf(out, n, "sh%d", e->sym);
    else if (is_param(c, e->sym)) snprintf(out, n, "p%d", e->sym);
    else                       snprintf(out, n, "s%d", e->sym);
}

/* ---- control-flow uniformity --------------------------------------------- */
static int is_tidx(gctx *c, kfe_expr *e)
{
    if (!e) return 0;
    if (e->kind == E_SWIZZLE && e->nswiz == 1 &&
        (unsigned char)e->swizzle[0] == 0 && e->a &&
        e->a->kind == E_VAR && e->a->cuda_builtin == KFE_CVAR_THREAD_IDX)
        return 1;
    if (e->kind == E_VAR && e->cuda_builtin == KFE_CVAR_NONE && !e->is_global &&
        e->sym >= 0 && e->sym < KFE_MAX_SYMS)
        return c->sym_tidx[e->sym];
    return 0;
}

static int expr_unif(gctx *c, kfe_expr *e)
{
    int u, v, i;
    if (!e) return UNIF_WG;
    switch (e->kind) {
    case E_CONST_INT: case E_CONST_FLOAT: return UNIF_WG;
    case E_VAR:
        if (e->cuda_builtin == KFE_CVAR_THREAD_IDX) return UNIF_DIV;
        if (e->cuda_builtin != KFE_CVAR_NONE) return UNIF_WG;
        if (e->is_global) return UNIF_DIV;
        if (e->sym >= 0 && e->sym < KFE_MAX_SYMS) {
            if (is_param(c, e->sym)) return UNIF_WG;
            return c->sym_unif[e->sym];
        }
        return UNIF_DIV;
    case E_SWIZZLE:
        /* threadIdx.y/z are warp-constant (local_size_x is a multiple of 32) */
        if (e->a && e->a->kind == E_VAR &&
            e->a->cuda_builtin == KFE_CVAR_THREAD_IDX && e->nswiz == 1) {
            int k = (unsigned char)e->swizzle[0];
            return (k == 1 || k == 2) ? UNIF_WARP : UNIF_DIV;
        }
        return expr_unif(c, e->a);
    case E_CAST:
        /* pointer->integer alignment probe emits constant 0 */
        if (e->a && e->a->type.pointer && !e->type.pointer) return UNIF_WG;
        return expr_unif(c, e->a);
    case E_BINOP:
        /* warp-id extraction: tid.x >> 5, tid.x / 32, tid.x & ~31 */
        if (is_tidx(c, e->a) && e->b && e->b->kind == E_CONST_INT) {
            if (e->op == OP_SHR && e->b->li >= 5) return UNIF_WARP;
            if (e->op == OP_DIV && e->b->li >= 32) return UNIF_WARP;
            if (e->op == OP_BAND && (e->b->li & 31) == 0) return UNIF_WARP;
        }
        u = expr_unif(c, e->a); v = expr_unif(c, e->b);
        return u < v ? u : v;
    case E_UNOP: case E_POSTOP: return expr_unif(c, e->a);
    case E_ASSIGN:
        u = expr_unif(c, e->a); v = expr_unif(c, e->b);
        return u < v ? u : v;
    case E_TERNARY:
        u = expr_unif(c, e->a);
        v = expr_unif(c, e->b); if (v < u) u = v;
        v = expr_unif(c, e->c); if (v < u) u = v;
        return u;
    case E_CALL:
        if (e->is_builtin) {
            switch (e->builtin_id) {
            case BI_SHFL: case BI_SHFL_XOR: case BI_SHFL_DOWN: case BI_SHFL_UP:
            case BI_IMMA: case BI_IMMA8: case BI_OMMA:
                return UNIF_DIV;
            case BI_BARRIER: return UNIF_WG;
            default: break;
            }
            u = UNIF_WG;   /* pure math preserves uniformity */
            for (i = 0; i < e->nargs; i++) {
                v = expr_unif(c, e->args[i]);
                if (v < u) u = v;
            }
            return u;
        }
        /* a device helper whose body reads no thread-divergent source is a
         * pure function of its arguments: uniform args give a uniform result
         * (e.g. a launch-shape predicate gating a barrier-bearing branch) */
        if (e->callee && e->callee->is_device && e->callee->body &&
            !stmt_div_taint(c->prog, e->callee->body, 0)) {
            u = UNIF_WG;
            for (i = 0; i < e->nargs; i++) {
                v = expr_unif(c, e->args[i]);
                if (v < u) u = v;
            }
            return u;
        }
        return UNIF_DIV;   /* device call result: conservatively divergent */
    case E_COMPOUND:
        u = UNIF_WG;
        for (i = 0; i < e->ninit; i++) {
            v = expr_unif(c, e->init[i]);
            if (v < u) u = v;
        }
        return u;
    default:
        return UNIF_DIV;   /* buffer/shared reads, fields, ... */
    }
}

/* record a declared symbol's uniformity (predicated decls inherit the
 * predicate's level: inactive lanes keep the warp-consistent default) */
static void record_decl_unif(gctx *c, kfe_stmt *s)
{
    int u;
    if (s->sym < 0 || s->sym >= KFE_MAX_SYMS) return;
    u = s->init ? expr_unif(c, s->init) : UNIF_DIV;
    if (c->pred_sym >= 0 && c->sym_unif[c->pred_sym] < u)
        u = c->sym_unif[c->pred_sym];
    c->sym_unif[s->sym] = u;
    c->sym_tidx[s->sym] = s->init ? is_tidx(c, s->init) : 0;
}

/* ---- pointer model ------------------------------------------------------- */
/* static SSBO binding of a pointer expression (root param) */
static int pb_depth;
static int ptr_binding(gctx *c, kfe_expr *e)
{
    if (!e || pb_depth > 48) return -1;
    pb_depth++;
    /* A null pointer constant has no target.  The fused GEMV entries pass NULL
     * for the matrices they do not use and guard every use with if (Wn), so
     * bind it to SSBO 0 offset 0: the truthiness test sees 0 and no dereference
     * happens.  Dereferencing it would be undefined in CUDA as well. */
    if (e->kind == E_CONST_INT && e->li == 0) return 0;
    if (e->kind == E_VAR) {
        int r = -1;
        if (e->sym >= 0 && e->sym < KFE_MAX_SYMS) {
            r = c->sym_binding[e->sym];
            if (r < 0 && c->sym_pinit[e->sym])
                r = ptr_binding(c, c->sym_pinit[e->sym]);
        }
        pb_depth--;
        return r;
    }
    if (e->kind == E_FIELD && e->a && e->a->kind == E_VAR &&
        e->a->sym >= 0 && e->a->sym < KFE_MAX_SYMS &&
        e->field_index >= 0 && e->field_index < 8) {
        int r = c->fbind[e->a->sym][e->field_index];
        pb_depth--;
        return r;
    }
    if (e->kind == E_CAST || (e->kind == E_BINOP && (e->op == OP_ADD || e->op == OP_SUB))) {
        int r = ptr_binding(c, e->a); pb_depth--; return r;
    }
    if (e->kind == E_COMPOUND && e->ninit == 1 && e->init[0]) {
        int r = ptr_binding(c, e->init[0]); pb_depth--; return r;
    }
    if (e->kind == E_TERNARY) {
        int b = ptr_binding(c, e->b);
        if (b < 0) b = ptr_binding(c, e->c);
        pb_depth--;
        return b;
    }
    pb_depth--;
    return -1;
}

/* shared-array target of a pointer expression: the shared symbol it points
 * into (>= 0), or -1 when the pointer targets an SSBO.  A __shared__ array
 * decays to a pointer into its own storage; pointer locals carry the target
 * recorded at their declaration. */
static int ps_depth;
static int ptr_shref(gctx *c, kfe_expr *e)
{
    if (!e || ps_depth > 48) return -1;
    ps_depth++;
    if (e->kind == E_VAR) {
        int r = -1;
        if (e->sym >= 0 && e->sym < KFE_MAX_SYMS) {
            if (shared_index(c, e->sym) >= 0) r = e->sym;
            else {
                r = c->sym_shref[e->sym];
                if (r < 0 && c->sym_pinit[e->sym])
                    r = ptr_shref(c, c->sym_pinit[e->sym]);
            }
        }
        ps_depth--;
        return r;
    }
    if (e->kind == E_CAST || (e->kind == E_BINOP && (e->op == OP_ADD || e->op == OP_SUB))) {
        int r = ptr_shref(c, e->a); ps_depth--; return r;
    }
    if (e->kind == E_COMPOUND && e->ninit == 1 && e->init[0]) {
        int r = ptr_shref(c, e->init[0]); ps_depth--; return r;
    }
    if (e->kind == E_TERNARY) {
        int s = ptr_shref(c, e->b);
        if (s < 0) s = ptr_shref(c, e->c);
        ps_depth--;
        return s;
    }
    ps_depth--;
    return -1;
}

/* emit a pointer expression as a uint byte offset */
/* private local array that a pointer expression targets, or -1.  Only such
 * pointers may use the direct-indexing fallback; SSBO/shared pointers must
 * keep their typed emit_ptr_read/write path (vec4 loads would otherwise
 * degrade to scalars and break ?: type matching). */
static int larr_depth;
static int larr_sym(gctx *c, kfe_expr *e)
{
    if (!e || larr_depth > 8) return -1;
    larr_depth++;
    if (e->kind == E_CAST || (e->kind == E_BINOP && (e->op == OP_ADD || e->op == OP_SUB))) {
        int r = larr_sym(c, e->a); larr_depth--; return r;
    }
    if (e->kind == E_COMPOUND && e->ninit == 1 && e->init[0]) {
        int r = larr_sym(c, e->init[0]); larr_depth--; return r;
    }
    if (e->kind == E_VAR && e->sym >= 0 && e->sym < c->fn->nsyms) {
        int r = -1;
        if ((c->fn->syms[e->sym].is_array || shared_index(c, e->sym) >= 0) &&
            !is_param(c, e->sym))
            r = e->sym;
        else if (c->sym_pinit[e->sym])
            r = larr_sym(c, c->sym_pinit[e->sym]);
        larr_depth--;
        return r;
    }
    larr_depth--;
    return -1;
}

static int emit_ptr(gctx *c, kfe_expr *e)
{
    if (!e) DECLINE("empty pointer expression");
    if (e->kind == E_VAR) {
        if (e->sym >= 0 && e->sym < KFE_MAX_SYMS && c->sym_alias[e->sym] >= 0)
            DECLINE("aliased local used as a buffer pointer");
        if (shared_index(c, e->sym) >= 0) { gf(c, "0u"); return 0; } /* sh base */
        if (is_param(c, e->sym)) { gf(c, "0u"); return 0; }  /* param base */
        if (e->sym < c->fn->nsyms && c->fn->syms[e->sym].is_array) {
            gf(c, "0u"); return 0;
        }
        gf(c, "s%d", e->sym); return 0;                      /* local offset */
    }
    if (e->kind == E_FIELD && e->a && e->a->kind == E_VAR &&
        e->a->type.str && !e->a->type.str->is_union &&
        e->field_index >= 0 && e->field_index < e->a->type.str->nfields) {
        char nm[24];
        sym_name(c, e->a, nm, sizeof nm);
        gf(c, "%s.%s", nm, e->a->type.str->fields[e->field_index].name);
        return 0;
    }
    if (e->kind == E_CAST) return emit_ptr(c, e->a);
    if (e->kind == E_BINOP && (e->op == OP_ADD || e->op == OP_SUB)) {
        kfe_type pt = e->a->type;
        int esz;
        pt.pointer = 0;
        esz = type_bytes(&pt);
        gf(c, "(");
        if (emit_ptr(c, e->a) != 0) return -1;
        gf(c, " %s uint(", e->op == OP_ADD ? "+" : "-");
        if (eexpr(c, e->b) != 0) return -1;
        gf(c, ") * %du)", esz);
        return 0;
    }
    if (e->kind == E_TERNARY) {
        gf(c, "(");
        if (econd(c, e->a) != 0) return -1;
        gf(c, " ? ");
        if (emit_ptr(c, e->b) != 0) return -1;
        gf(c, " : ");
        if (emit_ptr(c, e->c) != 0) return -1;
        gf(c, ")");
        return 0;
    }
    if (e->kind == E_COMPOUND && e->ninit == 1 && e->init[0])
        return emit_ptr(c, e->init[0]);
    if (e->kind == E_CONST_INT && e->li == 0) { gf(c, "0u"); return 0; }
    DECLINE("unsupported pointer expression");
}

/* integer zero / NULL constant (NULL parses as a pointer-typed 0) */
static int is_null_const(kfe_expr *e)
{
    if (!e) return 0;
    if (e->kind == E_CAST) return is_null_const(e->a);
    return e->kind == E_CONST_INT && e->li == 0;
}

/* emit a bool: pointer expression `e` is non-null.  Parameter pointers carry
 * no address in the byte-offset model, so nullness comes from the
 * launcher-set u_null_mask uniform (bit per SSBO binding, 1 = null). */
static int pn_depth;
static int emit_ptr_nonnull(gctx *c, kfe_expr *e)
{
    if (!e) DECLINE("empty pointer condition");
    if (e->kind == E_CAST) return emit_ptr_nonnull(c, e->a);
    if (is_null_const(e)) { gf(c, "false"); return 0; }
    if (e->kind == E_TERNARY) {
        gf(c, "(");
        if (econd(c, e->a) != 0) return -1;
        gf(c, " ? ");
        if (emit_ptr_nonnull(c, e->b) != 0) return -1;
        gf(c, " : ");
        if (emit_ptr_nonnull(c, e->c) != 0) return -1;
        gf(c, ")");
        return 0;
    }
    if (e->kind == E_VAR) {
        if (shared_index(c, e->sym) >= 0) { gf(c, "true"); return 0; }
        /* an inlined pointer param bound to NULL is statically false */
        if (e->sym >= 0 && e->sym < KFE_MAX_SYMS && c->sym_isnull[e->sym]) {
            gf(c, "false"); return 0;
        }
        if (e->sym >= 0 && e->sym < KFE_MAX_SYMS) {
            if (c->sym_pinit[e->sym] && pn_depth < 12) {
                int r;
                pn_depth++;
                r = emit_ptr_nonnull(c, c->sym_pinit[e->sym]);
                pn_depth--;
                return r;
            }
            int b = c->sym_binding[e->sym];
            if (b >= 0) {
                c->null_mask_present = 1;
                gf(c, "((u_null_mask & 0x%xu) == 0u)", 1u << b);
                return 0;
            }
        }
    }
    if (e->kind == E_COMPOUND && e->ninit == 1 && e->init[0])
        return emit_ptr_nonnull(c, e->init[0]);
    DECLINE("pointer truth test on non-parameter pointer");
}

/* emit the uint byte address of pointee element `index` through pointer `base`
 * as `(ptr(base) + uint(index) * esz)`.  Pure expression, safe to re-emit. */
static int emit_ba(gctx *c, kfe_expr *base, kfe_expr *index, int esz)
{
    gf(c, "(");
    if (emit_ptr(c, base) != 0) return -1;
    gf(c, " + uint(");
    if (index) { if (eexpr(c, index) != 0) return -1; }
    else       gf(c, "0");
    gf(c, ") * %du)", esz);
    return 0;
}

/* pointer expression provably 4-byte aligned: a whole-word access through a
 * byte/halfword buffer can then index words directly.  The Adreno compiler
 * cannot cancel the byte model's `* 4u` / `/ 4u` pair (unsigned wrap makes
 * the rewrite illegal in general), so every load otherwise carries a
 * redundant shift pair. */
static int ptr_align4(gctx *c, kfe_expr *e, int depth)
{
    if (!s_word_index || !e || depth > 12) return 0;
    if (e->kind == E_CONST_INT) return (e->li & 3) == 0;
    if (e->kind == E_CAST || (e->kind == E_COMPOUND && e->ninit == 1 && e->init[0]))
        return ptr_align4(c, e->kind == E_CAST ? e->a : e->init[0], depth + 1);
    if (e->kind == E_VAR) {
        if (e->sym < 0 || e->sym >= KFE_MAX_SYMS) return 0;
        if (shared_index(c, e->sym) >= 0) return 1;
        /* only POINTER params carry base address 0; a scalar int param
         * (e.g. hd) is a runtime value, not an aligned byte offset */
        if (is_param(c, e->sym))
            return e->sym < c->fn->nsyms && c->fn->syms[e->sym].type.pointer;
        if (e->sym < c->fn->nsyms && c->fn->syms[e->sym].is_array) return 1;
        if (c->sym_pinit[e->sym])
            return ptr_align4(c, c->sym_pinit[e->sym], depth + 1);
        if (c->sym_vinit[e->sym])
            return ptr_align4(c, c->sym_vinit[e->sym], depth + 1);
        return 0;
    }
    if (e->kind == E_BINOP && (e->op == OP_ADD || e->op == OP_SUB))
        return ptr_align4(c, e->a, depth + 1) && ptr_align4(c, e->b, depth + 1);
    if (e->kind == E_BINOP && e->op == OP_MUL) {
        if (e->b && e->b->kind == E_CONST_INT && (e->b->li & 3) == 0) return 1;
        if (e->a && e->a->kind == E_CONST_INT && (e->a->li & 3) == 0) return 1;
        return ptr_align4(c, e->a, depth + 1) || ptr_align4(c, e->b, depth + 1);
    }
    if (e->kind == E_TERNARY)
        return ptr_align4(c, e->b, depth + 1) && ptr_align4(c, e->c, depth + 1);
    return 0;
}

/* word form of a provably 4-aligned byte expression: strip the trailing
 * `* 4u` factor so `(X * 4u) / 4u` becomes `X` instead of a runtime shift
 * pair the Adreno compiler cannot cancel.  Returns -1 when the expression
 * has no clean word form (caller falls back to `expr / 4u`).  Only call on
 * expressions that pass ptr_align4: the rewrite keeps the low 30 bits, and
 * alignment is what makes the byte value a whole-word multiple. */
static int word_form_emit(gctx *c, kfe_expr *e, int depth)
{
    if (!e || depth > 12) return -1;
    if (e->kind == E_CONST_INT) {
        if ((e->li & 3) != 0) return -1;
        gf(c, "%du", (unsigned)(e->li / 4));
        return 0;
    }
    if (e->kind == E_CAST || (e->kind == E_COMPOUND && e->ninit == 1 && e->init[0]))
        return word_form_emit(c, e->kind == E_CAST ? e->a : e->init[0], depth + 1);
    if (e->kind == E_VAR) {
        if (e->sym < 0 || e->sym >= KFE_MAX_SYMS) return -1;
        /* shared/param/local-array bases carry byte offset 0: word base 0.
         * Only pointer symbols qualify — a scalar param/local holds a runtime
         * value, expanding it to 0u would zero the whole address. */
        if (shared_index(c, e->sym) >= 0 ||
            (is_param(c, e->sym) && e->sym < c->fn->nsyms &&
             c->fn->syms[e->sym].type.pointer)) {
            gf(c, "0u");
            return 0;
        }
        if (e->sym < c->fn->nsyms && c->fn->syms[e->sym].is_array &&
            c->fn->syms[e->sym].type.pointer) {
            gf(c, "0u");
            return 0;
        }
        if (c->sym_pinit[e->sym] && ptr_align4(c, c->sym_pinit[e->sym], 0))
            return word_form_emit(c, c->sym_pinit[e->sym], depth + 1);
        if (c->sym_vinit[e->sym] && ptr_align4(c, c->sym_vinit[e->sym], 0))
            return word_form_emit(c, c->sym_vinit[e->sym], depth + 1);
        return -1;
    }
    if (e->kind == E_BINOP && (e->op == OP_ADD || e->op == OP_SUB)) {
        if (!ptr_align4(c, e->a, 0) || !ptr_align4(c, e->b, 0)) return -1;
        gf(c, "(");
        if (word_form_emit(c, e->a, depth + 1) != 0) return -1;
        gf(c, " %s ", e->op == OP_ADD ? "+" : "-");
        if (word_form_emit(c, e->b, depth + 1) != 0) return -1;
        gf(c, ")");
        return 0;
    }
    if (e->kind == E_BINOP && e->op == OP_MUL) {
        kfe_expr *k = NULL, *o = NULL;
        if (e->b && e->b->kind == E_CONST_INT && (e->b->li & 3) == 0) { k = e->b; o = e->a; }
        else if (e->a && e->a->kind == E_CONST_INT && (e->a->li & 3) == 0) { k = e->a; o = e->b; }
        if (k) {
            long f = k->li / 4;
            gf(c, "(uint(");
            if (eexpr(c, o) != 0) return -1;
            if (f == 1) { gf(c, "))"); return 0; }
            gf(c, ") * %ldu)", f);
            return 0;
        }
        if (ptr_align4(c, e->a, 0)) {
            gf(c, "(");
            if (word_form_emit(c, e->a, depth + 1) != 0) return -1;
            gf(c, " * uint(");
            if (eexpr(c, e->b) != 0) return -1;
            gf(c, "))");
            return 0;
        }
        if (ptr_align4(c, e->b, 0)) {
            gf(c, "(uint(");
            if (eexpr(c, e->a) != 0) return -1;
            gf(c, ") * ");
            if (word_form_emit(c, e->b, depth + 1) != 0) return -1;
            gf(c, ")");
            return 0;
        }
        return -1;
    }
    if (e->kind == E_TERNARY) {
        if (!ptr_align4(c, e->b, 0) || !ptr_align4(c, e->c, 0)) return -1;
        gf(c, "(");
        if (econd(c, e->a) != 0) return -1;
        gf(c, " ? ");
        if (word_form_emit(c, e->b, depth + 1) != 0) return -1;
        gf(c, " : ");
        if (word_form_emit(c, e->c, depth + 1) != 0) return -1;
        gf(c, ")");
        return 0;
    }
    return -1;
}

/* transactional wrapper: a failed word form must leave no partial output */
static int word_form(gctx *c, kfe_expr *e, int depth)
{
    size_t mark = c->len;
    if (word_form_emit(c, e, depth) != 0) {
        c->len = mark;
        c->buf[mark] = '\0';
        return -1;
    }
    return 0;
}

/* pointee byte size of the root pointer behind arithmetic/casts: the unit of
 * the pointer's offset arithmetic.  A byte pointer (uint8_t*) has esz 1, so
 * its offsets are bytes and word_form's /4 byte model applies.  A float/uint
 * pointer has esz 4: its offsets are already in word units, so dividing them
 * by 4 misindexes the access (e.g. the Q4_K word-dot x window read through an
 * inlined const float* parameter).  word_form is only valid for a byte root. */
static int root_ptr_esz(gctx *c, kfe_expr *e, int depth)
{
    if (!e || depth > 12) return 1;
    if (e->kind == E_CAST) return root_ptr_esz(c, e->a, depth + 1);
    if (e->kind == E_COMPOUND && e->ninit == 1 && e->init[0])
        return root_ptr_esz(c, e->init[0], depth + 1);
    if (e->kind == E_BINOP && (e->op == OP_ADD || e->op == OP_SUB))
        return root_ptr_esz(c, e->a, depth + 1);
    if (e->kind == E_VAR && e->sym >= 0 && e->sym < c->fn->nsyms) {
        kfe_type t = c->fn->syms[e->sym].type;
        int esz;
        t.pointer = 0;
        esz = type_bytes(&t);
        return esz > 0 ? esz : 1;
    }
    return 1;
}

/* whole-word index of a 4-byte pointee: `ptr/4 + index` when the pointer is
 * provably 4-aligned, else the byte address divided by 4.  Only used in pure
 * expression context (ba_tmp NULL): a hoisted address may carry side-effecting
 * index exprs that must not be re-emitted. */
static int emit_wi(gctx *c, kfe_expr *base, kfe_expr *index)
{
    if (ptr_align4(c, base, 0)) {
        size_t mark = c->len;
        /* the expanded word form may mix int uniforms with uint literals;
         * GLSL ES needs the explicit conversion the byte model had.  The
         * word_form /4 rewrite is only correct for a byte-rooted pointer;
         * non-byte roots (float/uint) use the exact emit_ptr byte address /4. */
        int byte_root = (root_ptr_esz(c, base, 0) == 1);
        gf(c, "(uint(");
        if (!byte_root || word_form(c, base, 0) != 0) {
            c->len = mark;
            c->buf[mark] = '\0';
            gf(c, "(");
            if (emit_ptr(c, base) != 0) return -1;
            gf(c, " / 4u");
        } else {
            gf(c, ")");
        }
        if (index) {
            gf(c, " + uint(");
            if (eexpr(c, index) != 0) return -1;
            gf(c, ")");
        }
        gf(c, ")");
        return 0;
    }
    return emit_ba(c, base, index, 4);
}

/* read a pointee of type `pt` (pointer stripped) at byte address of `base`
 * plus `index` elements.  shref >= 0: the pointer targets __shared__ array
 * `shref` (direct element index); otherwise SSBO `binding`.  When ba_tmp is
 * non-NULL the byte address was already hoisted into that uint temp
 * (statement context); otherwise the address expression is re-emitted. */
/* a pointer expression statically bound to NULL: dereferencing it is UB in
 * CUDA, so emit a type-correct zero / drop the store instead of a byte access
 * through the NULL fallback binding (which would be ill-typed in GLSL). */
static int pnull_depth;
static int ptr_is_null(gctx *c, kfe_expr *e)
{
    if (!e || pnull_depth > 12) return 0;
    pnull_depth++;
    {
        int r = 0;
        if (e->kind == E_CAST) r = ptr_is_null(c, e->a);
        else if (e->kind == E_COMPOUND && e->ninit == 1 && e->init[0])
            r = ptr_is_null(c, e->init[0]);
        else if (e->kind == E_BINOP && (e->op == OP_ADD || e->op == OP_SUB))
            r = ptr_is_null(c, e->a);
        else if (e->kind == E_CONST_INT && e->li == 0) r = 1;
        else if (e->kind == E_TERNARY)
            r = ptr_is_null(c, e->b) && ptr_is_null(c, e->c);
        else if (e->kind == E_VAR && e->sym >= 0 && e->sym < KFE_MAX_SYMS) {
            /* nullness is fixed at declaration / inline-param binding time;
             * following later assignments would mark a live pointer null just
             * because a runtime-dead branch assigned NULL to it. */
            r = c->sym_isnull[e->sym];
        }
        pnull_depth--;
        return r;
    }
}

/* root pointer symbol behind arithmetic/casts, for binding dispatch */
static int bind_root(gctx *c, kfe_expr *e)
{
    int d = 0;
    while (e && d++ < 16) {
        if (e->kind == E_VAR) {
            int sy = (e->sym >= 0 && e->sym < KFE_MAX_SYMS) ? e->sym : -1;
            if (sy < 0) return -1;
            if (c->sym_nbl[sy] > 1) return sy;
            if (c->sym_pinit[sy]) { e = c->sym_pinit[sy]; continue; }
            return sy;
        }
        if (e->kind == E_CAST || (e->kind == E_BINOP && (e->op == OP_ADD || e->op == OP_SUB)))
            e = e->a;
        else if (e->kind == E_COMPOUND && e->ninit == 1 && e->init[0])
            e = e->init[0];
        else break;
    }
    return -1;
}

/* NIR bcsel evaluates both arms, so a binding-selector ternary would load
 * every candidate buffer at the same byte offset.  The unselected ones can be
 * out of range there, which faults the MMU; steer them to element 0 instead. */
static int emit_ba_rd(gctx *c, kfe_expr *base, kfe_expr *index, int esz,
                      const char *ba_tmp)
{
    if (c->rd_guard) gf(c, "((%s) ? (", c->rd_guard);
    if (ba_tmp) gf(c, "%s", ba_tmp);
    else if (emit_ba(c, base, index, esz) != 0) return -1;
    if (c->rd_guard) gf(c, ") : 0u)");
    return 0;
}

static int emit_wi_rd(gctx *c, kfe_expr *base, kfe_expr *index,
                      const char *ba_tmp)
{
    if (!s_word_index) {
        if (emit_ba_rd(c, base, index, 4, ba_tmp) != 0) return -1;
        gf(c, " / 4u");
        return 0;
    }
    if (c->rd_guard) gf(c, "((%s) ? (", c->rd_guard);
    if (ba_tmp) gf(c, "%s%s", ba_tmp, c->wi_override ? "" : " / 4u");
    else if (ptr_align4(c, base, 0)) {
        if (emit_wi(c, base, index) != 0) return -1;
    } else {
        if (emit_ba(c, base, index, 4) != 0) return -1;
        gf(c, " / 4u");
    }
    if (c->rd_guard) gf(c, ") : 0u)");
    return 0;
}

static int emit_ptr_read(gctx *c, int binding, kfe_expr *base, kfe_expr *index,
                         kfe_type pt, const char *ba_tmp, int shref)
{
    int kind = c->ssbo_elem[binding];
    int esz = type_bytes(&pt);
    pt.pointer = 0;
    if (!c->no_dispatch && shref < 0 && base) {
        int sy = bind_root(c, base), k;
        if (sy >= 0 && c->sym_nbl[sy] > 1) {
        const char *save_guard = c->rd_guard;
        char gbuf[40];
        c->no_dispatch = 1;
        gf(c, "(");
        for (k = 0; k < c->sym_nbl[sy]; k++) {
            if (k) gf(c, " : ");
            gf(c, "(bs%d == %du) ? ", sy, k);
            snprintf(gbuf, sizeof gbuf, "bs%d == %du", sy, k);
            c->rd_guard = gbuf;
            if (emit_ptr_read(c, c->sym_blist[sy][k], base, index, pt,
                              ba_tmp, shref) != 0) {
                c->rd_guard = save_guard; c->no_dispatch = 0; return -1;
            }
        }
        gf(c, " : ");
        snprintf(gbuf, sizeof gbuf, "bs%d >= %du", sy, c->sym_nbl[sy]);
        c->rd_guard = gbuf;
        if (emit_ptr_read(c, c->sym_blist[sy][0], base, index, pt,
                          ba_tmp, shref) != 0) {
            c->rd_guard = save_guard; c->no_dispatch = 0; return -1;
        }
        gf(c, ")");
        c->rd_guard = save_guard;
        c->no_dispatch = 0;
        return 0;
        }
    }
    if (shref < 0 && ptr_is_null(c, base)) {
        char tn[24];
        if (tname(c, &pt, tn, sizeof tn) != 0) return -1;
        if (pt.vec > 1) {
            int k;
            gf(c, "%s(", tn);
            for (k = 0; k < pt.vec; k++) {
                if (k) gf(c, ", ");
                gf(c, "%s", is_float_t(pt) ? "0.0" : "0");
            }
            gf(c, ")");
        } else {
            gf(c, "%s(%s)", tn, is_float_t(pt) ? "0.0" : "0");
        }
        return 0;
    }
    if (shref >= 0) {
        if (pt.vec > 1) {
            /* pointee identical to the shared element type (e.g. uint2 of a
             * uint2 array): one direct index yields the whole vector */
            if (shref < c->fn->nsyms &&
                c->fn->syms[shref].type.base == pt.base &&
                c->fn->syms[shref].type.vec == pt.vec) {
                int esz2 = type_bytes(&c->fn->syms[shref].type);
                if (esz2 < 1) esz2 = 1;
                gf(c, "sh%d[", shref);
                if (emit_ba_rd(c, base, index, esz2, ba_tmp) != 0) return -1;
                gf(c, " / %du]", esz2);
                return 0;
            }
            /* floatN view of a float shared array: N consecutive elements */
            char tn[24];
            int k;
            if (pt.base != KFE_FLOAT || shref >= c->fn->nsyms ||
                c->fn->syms[shref].type.base != KFE_FLOAT)
                DECLINE("vector read of non-float shared array");
            if (tname(c, &pt, tn, sizeof tn) != 0) return -1;
            gf(c, "%s(", tn);
            for (k = 0; k < pt.vec; k++) {
                if (k) gf(c, ", ");
                gf(c, "sh%d[", shref);
                if (emit_ba_rd(c, base, index, esz, ba_tmp) != 0) return -1;
                gf(c, " / 4u + %du]", k);
            }
            gf(c, ")");
            return 0;
        }
        gf(c, "sh%d[", shref);
        if (emit_ba_rd(c, base, index, esz, ba_tmp) != 0) return -1;
        gf(c, " / %du]", esz);
        return 0;
    }
    if (pt.base == KFE_FLOAT && pt.vec == 4) {
        int k;
        kfe_expr four = { .kind = E_CONST_INT, .li = 4, .sym = -1 };
        kfe_expr scaled = { .kind = E_BINOP, .op = OP_MUL, .a = index, .b = &four, .sym = -1 };
        if (index) four.type = scaled.type = index->type;
        gf(c, "vec4(");
        for (k = 0; k < 4; k++) {
            if (k) gf(c, ", ");
            gf(c, "b%d[", binding);
            if (s_word_index && !ba_tmp) {
                if (emit_wi_rd(c, base, index ? &scaled : NULL, NULL) != 0) return -1;
            } else {
                if (emit_ba_rd(c, base, index, esz, ba_tmp) != 0) return -1;
                gf(c, " / 4u");
            }
            gf(c, " + %du]", k);
        }
        gf(c, ")");
        return 0;
    }
    /* vector pointee viewed over a byte/halfword buffer: N consecutive
     * scalar reads of the component type, assembled into the vector. */
    if (pt.vec > 1 && (kind == KMETA_ELEM_UINT8 || kind == KMETA_ELEM_UINT16)) {
        char tn[24];
        kfe_type st = pt;
        int k,cesz;
        st.vec = 1;
        cesz = type_bytes(&st);
        if (tname(c, &pt, tn, sizeof tn) != 0) return -1;
        /* a 32-bit component over a byte buffer is a whole word, not a byte
         * extract: load consecutive words directly. */
        if (cesz == 4) {
            gf(c, "%s(", tn);
            for (k = 0; k < pt.vec; k++) {
                if (k) gf(c, ", ");
                if (st.base == KFE_FLOAT) gf(c, "uintBitsToFloat(");
                gf(c, "b%d[", binding);
                if (emit_wi_rd(c, base, index, ba_tmp) != 0) return -1;
                gf(c, " + %du]", k);
                if (st.base == KFE_FLOAT) gf(c, ")");
            }
            gf(c, ")");
            return 0;
        }
        gf(c, "%s(", tn);
        for (k = 0; k < pt.vec; k++) {
            kfe_expr ke, *ip;
            if (k) gf(c, ", ");
            if (!index) {
                ke.kind = E_CONST_INT; ke.li = k; ke.type = st;
                ke.a = ke.b = ke.c = NULL; ke.sym = -1;
                ip = &ke;
            } else if (k == 0) {
                ip = index;
            } else {
                kfe_expr *kk = (kfe_expr *)calloc(1, sizeof(*kk));
                kk->kind = E_CONST_INT; kk->li = k; kk->type = index->type;
                ke.kind = E_BINOP; ke.op = OP_ADD;
                ke.a = index; ke.b = kk; ke.c = NULL;
                ke.type = index->type; ke.sym = -1;
                ip = &ke;
            }
            if (emit_ptr_read(c, binding, base, ip, st, ba_tmp, shref) != 0)
                return -1;
        }
        gf(c, ")");
        return 0;
    }
    /* float view over a byte/halfword buffer: load the containing 32-bit word
     * and reinterpret it, rather than masking out one byte. */
    if (pt.base == KFE_FLOAT && pt.vec == 1 &&
        (kind == KMETA_ELEM_UINT8 || kind == KMETA_ELEM_UINT16)) {
        gf(c, "uintBitsToFloat(b%d[", binding);
        if (emit_wi_rd(c, base, index, ba_tmp) != 0) return -1;
        gf(c, "])");
        return 0;
    }
    if ((kind == KMETA_ELEM_UINT8 || kind == KMETA_ELEM_UINT16) &&
        pt.vec == 1 && esz == 4) {
        gf(c, "b%d[", binding);
        if (emit_wi_rd(c, base, index, ba_tmp) != 0) return -1;
        gf(c, "]");
        return 0;
    }
    if (kind == KMETA_ELEM_UINT8 && esz == 1) {
        /* A signed pointee (int8_t) viewed over a byte buffer must sign-extend
         * after the mask; emitting the raw masked uint silently zero-extends
         * and corrupts e.g. the Q6_K int8 scales. */
        int sgn = (pt.base == KFE_CHAR);
        if (sgn) gf(c, "((int(");
        gf(c, "(b%d[", binding);
        if (emit_ba_rd(c, base, index, esz, ba_tmp) != 0) return -1;
        gf(c, " >> 2u] >> ((");
        if (emit_ba_rd(c, base, index, esz, ba_tmp) != 0) return -1;
        gf(c, " & 3u) * 8u)) & 0xffu");
        if (sgn) gf(c, ") << 24) >> 24)");
        return 0;
    }
    if (kind == KMETA_ELEM_UINT16 ||
        (kind == KMETA_ELEM_UINT8 && pt.vec == 1 && esz == 2)) {
        /* a halfword pointee reads 16 bits even over a byte buffer (e.g.
           qk_rd16's *(const uint16_t *)p over the Q4_K byte stream); the
           byte-extract below would drop the high byte of every scale pair */
        int sgn = (pt.base == KFE_SHORT);
        if (sgn) gf(c, "((int(");
        gf(c, "(b%d[", binding);
        if (emit_ba_rd(c, base, index, esz, ba_tmp) != 0) return -1;
        gf(c, " >> 2u] >> (((");
        if (emit_ba_rd(c, base, index, esz, ba_tmp) != 0) return -1;
        /* halfword select is bit 1 of the BYTE address: aligned halfword
         * offsets are even, so (ba & 1u) would always pick the low half */
        gf(c, " >> 1u) & 1u) * 16u)) & 0xffffu");
        if (sgn) gf(c, ") << 16) >> 16)");
        return 0;
    }
    /* 4-byte scalar element (float/int/uint) */
    gf(c, "b%d[", binding);
    if (esz == 4) {
        if (emit_wi_rd(c, base, index, ba_tmp) != 0) return -1;
        gf(c, "]");
    } else {
        if (emit_ba_rd(c, base, index, esz, ba_tmp) != 0) return -1;
        gf(c, " / 4u]");
    }
    return 0;
}

/* store `rhs` into the pointee element at base[index], emitting complete
 * GLSL statements (indent + ';' + newline).  The address (and, for
 * multi-store forms, the RHS) is hoisted into a temp so side-effecting
 * index/rhs expressions evaluate exactly once: a whole-word index when the
 * pointer is provably 4-aligned (the byte model's `* 4u` / `/ 4u` pair
 * cannot be cancelled by the Adreno compiler and blocks the NIR
 * load/store vectorizer), else the byte address.  float4 -> four scalar
 * stores; byte/halfword buffers -> read-modify-write of the containing
 * uint word. */
static int emit_ptr_write(gctx *c, int ind, int binding, kfe_expr *base,
                          kfe_expr *index, kfe_type pt, kfe_expr *rhs,
                          const char *aop, int shref)
{
    int kind = c->ssbo_elem[binding];
    if (shref < 0 && ptr_is_null(c, base)) return 0;   /* UB store: drop */
    if (!c->no_wdispatch && shref < 0 && base) {
        int sy = bind_root(c, base), k;
        if (sy >= 0 && c->sym_nbl[sy] > 1) {
        c->no_wdispatch = 1;
        for (k = 0; k < c->sym_nbl[sy]; k++) {
            indent(c, ind);
            gf(c, "%s (bs%d == %du)\n", k ? "else if" : "if", sy, k);
            indent(c, ind); gf(c, "{\n");
            if (emit_ptr_write(c, ind + 1, c->sym_blist[sy][k], base, index,
                               pt, rhs, aop, shref) != 0) { c->no_wdispatch = 0; return -1; }
            indent(c, ind); gf(c, "}\n");
        }
        c->no_wdispatch = 0;
        return 0;
        }
    }
    int esz = type_bytes(&pt);
    char ba[24], rv[24];
    pt.pointer = 0;
    /* whole-word hoist for 4-aligned 4-byte pointees: keeps the store index
     * a plain affine expr so consecutive stores can vectorize */
    int wi = esz == 4 && ptr_align4(c, base, 0);
    if (shref >= 0) {
        if (pt.vec > 1) {
            /* floatN view of a float shared array: N scalar element stores */
            static const char comp[4] = { 'x', 'y', 'z', 'w' };
            char tn[24];
            int k;
            if (strcmp(aop, "=") != 0)
                DECLINE("compound assign to vector shared pointer");
            if (pt.base != KFE_FLOAT || shref >= c->fn->nsyms ||
                c->fn->syms[shref].type.base != KFE_FLOAT)
                DECLINE("vector store to non-float shared array");
            if (tname(c, &pt, tn, sizeof tn) != 0) return -1;
            indent(c, ind);
            snprintf(ba, sizeof ba, "t%d", c->next_tmp++);
            gf(c, "uint %s = ", ba);
            if (emit_ba(c, base, index, esz) != 0) return -1;
            gf(c, ";\n");
            indent(c, ind);
            snprintf(rv, sizeof rv, "t%d", c->next_tmp++);
            gf(c, "%s %s = ", tn, rv);
            if (eexpr(c, rhs) != 0) return -1;
            gf(c, ";\n");
            for (k = 0; k < pt.vec; k++) {
                indent(c, ind);
                gf(c, "sh%d[%s / 4u + %du] = %s.%c;\n",
                   shref, ba, k, rv, comp[k]);
            }
            return 0;
        }
        /* shared target: one element store, GLSL handles compound ops */
        indent(c, ind);
        gf(c, "sh%d[", shref);
        if (emit_ba(c, base, index, esz) != 0) return -1;
        gf(c, " / %du] %s ", esz, aop);
        if (eexpr_as(c, &pt, rhs) != 0) return -1;
        gf(c, ";\n");
        return 0;
    }
    indent(c, ind);
    snprintf(ba, sizeof ba, "t%d", c->next_tmp++);
    gf(c, "uint %s = ", ba);
    if (wi) {
        if (emit_wi(c, base, index) != 0) return -1;
    } else if (emit_ba(c, base, index, esz) != 0) return -1;
    gf(c, ";\n");
    if (pt.base == KFE_FLOAT && pt.vec == 4) {
        static const char comp[4] = { 'x', 'y', 'z', 'w' };
        int k;
        if (strcmp(aop, "=") != 0) DECLINE("compound assign to float4 pointer");
        indent(c, ind);
        snprintf(rv, sizeof rv, "t%d", c->next_tmp++);
        gf(c, "vec4 %s = ", rv);
        if (eexpr(c, rhs) != 0) return -1;
        gf(c, ";\n");
        for (k = 0; k < 4; k++) {
            indent(c, ind);
            if (wi)
                gf(c, "b%d[%s + %du] = %s.%c;\n", binding, ba, k, rv, comp[k]);
            else
                gf(c, "b%d[%s / 4u + %du] = %s.%c;\n", binding, ba, k, rv, comp[k]);
        }
        return 0;
    }
    if (kind == KMETA_ELEM_UINT8 || kind == KMETA_ELEM_UINT16) {
        int shift = (kind == KMETA_ELEM_UINT8) ? 8 : 16;
        unsigned mask = (kind == KMETA_ELEM_UINT8) ? 0xffu : 0xffffu;
        if (strcmp(aop, "=") != 0) DECLINE("compound assign to byte buffer");
        indent(c, ind);
        snprintf(rv, sizeof rv, "t%d", c->next_tmp++);
        gf(c, "uint %s = uint(", rv);
        if (eexpr(c, rhs) != 0) return -1;
        gf(c, ") & 0x%xu;\n", mask);
        indent(c, ind);
        if (kind == KMETA_ELEM_UINT8) {
            gf(c, "b%d[%s >> 2u] = (b%d[%s >> 2u] & ~(0x%xu << ((%s & 3u) * %du)))"
                  " | (%s << ((%s & 3u) * %du));\n",
               binding, ba, binding, ba, mask, ba, shift,
               rv, ba, shift);
        } else {
            gf(c, "b%d[%s >> 2u] = (b%d[%s >> 2u] & ~(0x%xu << (((%s >> 1u) & 1u) * %du)))"
                  " | (%s << (((%s >> 1u) & 1u) * %du));\n",
               binding, ba, binding, ba, mask, ba, shift,
               rv, ba, shift);
        }
        return 0;
    }
    /* 4-byte scalar element */
    indent(c, ind);
    if (wi)
        gf(c, "b%d[%s] %s ", binding, ba, aop);
    else
        gf(c, "b%d[%s / 4u] %s ", binding, ba, aop);
    if (eexpr_as(c, &pt, rhs) != 0) return -1;
    gf(c, ";\n");
    return 0;
}

/* union bitcast field read: float field -> uintBitsToFloat(uint var) */
static int efield(gctx *c, kfe_expr *e)
{
    kfe_expr *base = e->a;
    if (base && base->kind == E_VAR && base->type.str &&
        base->type.str->is_union) {
        kfe_struct *s = base->type.str;
        kfe_type ft;
        char nm[24];
        if (e->field_index < 0 || e->field_index >= s->nfields)
            DECLINE("bad union field index");
        ft = s->fields[e->field_index].type;
        sym_name(c, base, nm, sizeof nm);
        if (is_float_t(ft)) gf(c, "uintBitsToFloat(%s)", nm);
        else                gf(c, "%s", nm);
        return 0;
    }
    if (base && base->type.str && !base->type.str->is_union &&
        e->field_index >= 0 && e->field_index < base->type.str->nfields) {
        if (base->kind == E_VAR) {
            char nm[24];
            sym_name(c, base, nm, sizeof nm);
            gf(c, "%s", nm);
        } else if (eexpr(c, base) != 0) {
            return -1;
        }
        gf(c, ".%s", base->type.str->fields[e->field_index].name);
        return 0;
    }
    DECLINE("non-union struct field access");
}

/* assignment as a full statement (handles pointer/union/scalar targets) */
/* Opt-in: allow warp shuffles inside divergent flow.  GA10B hardware SHFL
 * honours the explicit participant mask, so a partial-warp shuffle under a
 * divergent if is legal; the frontend restriction is conservative. */
/* Device-side allocation names: out of scope this period, so the refusal is
 * attributed to the capability it needs instead of a generic call complaint. */
static int is_alloc_name(const char *n)
{
    return n && (!strcmp(n, "malloc") || !strcmp(n, "free") ||
                 !strcmp(n, "calloc") || !strcmp(n, "realloc") ||
                 !strcmp(n, "operator new") || !strcmp(n, "operator delete") ||
                 !strcmp(n, "new") || !strcmp(n, "delete"));
}

static int div_shfl_ok(void)
{
    static int v = -1;
    if (v < 0) { const char *e = getenv("KUDACC_DIV_SHFL"); v = (e && e[0]=='1'); }
    return v;
}

/* Fold a compile-time uint32 (literal, possibly cast).  CUDA shuffle mask and
 * width must be known to check that the GLSL lowering preserves them. */
static int const_u32(kfe_expr *e, uint32_t *out)
{
    while (e && e->kind == E_CAST) e = e->a;
    if (!e || e->kind != E_CONST_INT) return 0;
    *out = (uint32_t)e->li;
    return 1;
}

/* An unmasked subgroupShuffleXor(delta) matches the CUDA masked form only if
 * every participating lane's partner is also participating. */
static int xor_within_mask(uint32_t mask, uint32_t delta)
{
    uint32_t l;
    if (delta >= 32) return 0;
    for (l = 0; l < 32; l++) {
        if (!(mask & (1u << l))) continue;
        if (!(mask & (1u << (l ^ delta)))) return 0;
    }
    return 1;
}


/* statically known condition: 1 true, 0 false, -1 unknown.  A pointer bound
 * to NULL is statically false, so its guarded body is dead and must not be
 * emitted (it would still be type-checked against the NULL SSBO binding). */
static int cs_depth;
static int cond_static(gctx *c, kfe_expr *e)
{
    if (!e) return -1;
    if (e->kind == E_CAST) return cond_static(c, e->a);
    if (e->kind == E_CONST_INT) return e->li != 0;
    if (e->kind == E_UNOP && e->op == OP_LNOT) {
        int v = cond_static(c, e->a);
        return v < 0 ? -1 : !v;
    }
    if (e->kind == E_VAR && e->type.pointer && e->sym >= 0 &&
        e->sym < KFE_MAX_SYMS) {
        if (c->sym_isnull[e->sym]) return 0;
        if (shared_index(c, e->sym) >= 0) return 1;
        if (c->sym_pinit[e->sym] && cs_depth < 12) {
            int v;
            cs_depth++;
            v = cond_static(c, c->sym_pinit[e->sym]);
            cs_depth--;
            return v;
        }
    }
    if (e->kind == E_BINOP && (e->op == OP_LAND || e->op == OP_LOR)) {
        int a = cond_static(c, e->a), b = cond_static(c, e->b);
        if (e->op == OP_LAND) {
            if (a == 0 || b == 0) return 0;
            if (a == 1 && b == 1) return 1;
        } else {
            if (a == 1 || b == 1) return 1;
            if (a == 0 && b == 0) return 0;
        }
    }
    return -1;
}

/* record a pointer binding; when a pointer takes more than one SSBO binding at
 * runtime, keep a selector so reads/writes can dispatch to the right buffer. */
static void bind_record(gctx *c, int sym, int b)
{
    int i;
    if (sym < 0 || sym >= KFE_MAX_SYMS || b < 0) return;
    for (i = 0; i < c->sym_nbl[sym]; i++)
        if (c->sym_blist[sym][i] == b) {
            if (c->sym_nbl[sym] > 1)
                gf(c, "bs%d = %du;\n", sym, i);
            return;
        }
    if (c->sym_nbl[sym] >= 8) return;
    c->sym_blist[sym][c->sym_nbl[sym]++] = b;
    if (c->sym_nbl[sym] > 1)
        gf(c, "bs%d = %du;\n", sym, c->sym_nbl[sym] - 1);
}

static int eassign_stmt(gctx *c, kfe_expr *e, int ind)
{
    const char *op = assign_op(e->op);
    kfe_expr *t = e->a;
    if (!op) DECLINE("unsupported assignment operator");
    /* an assignment can only lower the target's uniformity */
    if (t->kind == E_VAR && t->sym >= 0 && t->sym < KFE_MAX_SYMS &&
        !is_param(c, t->sym)) {
        int ru = expr_unif(c, e->b);
        if (c->pred_sym >= 0 && c->sym_unif[c->pred_sym] < ru)
            ru = c->sym_unif[c->pred_sym];
        if (ru < c->sym_unif[t->sym]) c->sym_unif[t->sym] = ru;
        c->sym_tidx[t->sym] = 0;
    }
    /* a reassigned scalar no longer carries its defining expr (declaration
     * init or inlined arg): drop the alignment-analysis hook so ptr_align4
     * stays conservative.  Compound ops count too: `p += 3` breaks 4-align. */
    if (t->kind == E_VAR && t->sym >= 0 && t->sym < KFE_MAX_SYMS &&
        !t->type.pointer)
        c->sym_vinit[t->sym] = NULL;
    /* assigning a pointer variable rebinds it: record the new target so later
     * derefs/indexes resolve (inlined pointer results are declared then assigned) */
    if (t->kind == E_VAR && t->type.str && !t->type.str->is_union &&
        t->sym >= 0 && t->sym < KFE_MAX_SYMS && e->op == OP_ASSIGN &&
        e->b && e->b->kind == E_VAR && e->b->sym >= 0 &&
        e->b->sym < KFE_MAX_SYMS) {
        int q;
        for (q = 0; q < 8; q++)
            c->fbind[t->sym][q] = c->fbind[e->b->sym][q];
    }
    if (t->kind == E_VAR && t->type.pointer && t->sym >= 0 &&
        t->sym < KFE_MAX_SYMS && e->op == OP_ASSIGN) {
        /* A runtime-dead branch assigning NULL must not clobber the live
         * binding, mark the pointer null, or add the read-only NULL fallback
         * as a dispatch candidate. */
        if (!ptr_is_null(c, e->b)) {
            c->sym_binding[t->sym] = ptr_binding(c, e->b);
            c->sym_shref[t->sym] = ptr_shref(c, e->b);
            c->sym_pinit[t->sym] = e->b;
            bind_record(c, t->sym, c->sym_binding[t->sym]);
        }
    }
    if (t->kind == E_INDEX && t->a && t->a->kind == E_VAR &&
        shared_index(c, t->a->sym) >= 0) {
        /* __shared__ array element store */
        kfe_type pt = t->a->type;
        pt.pointer = 0;
        indent(c, ind);
        gf(c, "sh%d[", t->a->sym);
        if (eexpr(c, t->b) != 0) return -1;
        gf(c, "] %s ", op);
        if (eexpr_as(c, &pt, e->b) != 0) return -1;
        gf(c, ";\n");
        return 0;
    }
    if (t->kind == E_INDEX && t->a && t->a->kind == E_VAR && t->a->sym >= 0 &&
        t->a->sym < c->fn->nsyms && c->fn->syms[t->a->sym].is_array &&
        t->a->type.as != KFE_AS_LOCAL) {
        /* private local array element */
        kfe_type pt = t->a->type;
        pt.pointer = 0;
        indent(c, ind);
        gf(c, "s%d[", t->a->sym);
        if (eexpr(c, t->b) != 0) return -1;
        gf(c, "] %s ", op);
        if (eexpr_as(c, &pt, e->b) != 0) return -1;
        gf(c, ";\n");
        return 0;
    }
    if (t->kind == E_INDEX && t->a && t->a->kind == E_FIELD &&
        t->a->array_len > 0) {
        kfe_type pt = t->a->type; pt.pointer = 0;
        indent(c, ind);
        if (eexpr(c, t->a) != 0) return -1;
        gf(c, "[");
        if (eexpr(c, t->b) != 0) return -1;
        gf(c, "] %s ", op);
        if (eexpr_as(c, &pt, e->b) != 0) return -1;
        gf(c, ";\n");
        return 0;
    }
    if (t->kind == E_INDEX && t->a && t->a->type.pointer) {
        int b = ptr_binding(c, t->a);
        int sh = ptr_shref(c, t->a);
        kfe_type pt;
        if (b < 0 && sh < 0) {
            kfe_expr *sub = t->a;
            if (t->a->kind == E_VAR && t->a->sym >= 0 &&
                t->a->sym < KFE_MAX_SYMS && c->sym_pinit[t->a->sym])
                sub = c->sym_pinit[t->a->sym];
            if (larr_sym(c, sub) >= 0 ||
                (sub->kind == E_FIELD && sub->array_len > 0)) {
                kfe_expr ix = *t, as = *e;
                ix.a = sub; as.a = &ix;
                return eassign_stmt(c, &as, ind);
            }
            DECLINE("assign to unknown buffer");
        }
        pt = t->a->type; pt.pointer = 0;
        return emit_ptr_write(c, ind, b, t->a, t->b, pt, e->b, op, sh);
    }
    if (t->kind == E_UNOP && t->op == OP_DEREF) {
        int b, sh;
        kfe_type pt;
        if (t->a && t->a->kind == E_VAR && t->a->sym >= 0 &&
            t->a->sym < KFE_MAX_SYMS && c->sym_alias[t->a->sym] >= 0) {
            /* write through a &local alias: plain variable assignment */
            int as = c->sym_alias[t->a->sym];
            int ru = expr_unif(c, e->b);
            if (c->pred_sym >= 0 && c->sym_unif[c->pred_sym] < ru)
                ru = c->sym_unif[c->pred_sym];
            if (ru < c->sym_unif[as]) c->sym_unif[as] = ru;
            pt = t->a->type; pt.pointer = 0;
            indent(c, ind);
            gf(c, "s%d %s ", as, op);
            if (eexpr_as(c, &pt, e->b) != 0) return -1;
            gf(c, ";\n");
            return 0;
        }
        b = ptr_binding(c, t->a);
        sh = ptr_shref(c, t->a);
        if (b < 0 && sh < 0) DECLINE("assign to unknown buffer (deref)");
        pt = t->a->type; pt.pointer = 0;
        return emit_ptr_write(c, ind, b, t->a, NULL, pt, e->b, op, sh);
    }
    if (t->kind == E_FIELD && t->a && t->a->type.str && t->a->type.str->is_union) {
        kfe_struct *s = t->a->type.str;
        kfe_type ft;
        char nm[24];
        if (t->field_index < 0 || t->field_index >= s->nfields)
            DECLINE("bad union field index");
        ft = s->fields[t->field_index].type;
        sym_name(c, t->a, nm, sizeof nm);
        indent(c, ind);
        if (is_float_t(ft)) {
            if (strcmp(op, "=") != 0) DECLINE("compound assign to union float");
            gf(c, "%s = floatBitsToUint(", nm);
            if (eexpr(c, e->b) != 0) return -1;
            gf(c, ");\n");
        } else {
            gf(c, "%s %s ", nm, op);
            if (eexpr(c, e->b) != 0) return -1;
            gf(c, ";\n");
        }
        return 0;
    }
    if (t->kind == E_FIELD && t->a && t->a->type.str &&
        !t->a->type.str->is_union &&
        t->field_index >= 0 && t->field_index < t->a->type.str->nfields) {
        indent(c, ind);
        if (t->a->kind == E_VAR) {
            char nm[24];
            sym_name(c, t->a, nm, sizeof nm);
            gf(c, "%s", nm);
        } else if (eexpr(c, t->a) != 0) {
            return -1;
        }
        gf(c, ".%s %s ", t->a->type.str->fields[t->field_index].name, op);
        if (t->type.pointer) {
            if (t->a->kind == E_VAR && t->a->sym >= 0 &&
                t->a->sym < KFE_MAX_SYMS && t->field_index < 8)
                c->fbind[t->a->sym][t->field_index] = ptr_binding(c, e->b);
            if (emit_ptr(c, e->b) != 0) return -1;
        } else {
            if (eexpr_as(c, &t->type, e->b) != 0) return -1;
        }
        gf(c, ";\n");
        return 0;
    }
    if (t->kind != E_VAR && t->kind != E_INDEX && t->kind != E_SWIZZLE)
        DECLINE("unsupported assignment target");
    if (t->kind == E_VAR && t->type.pointer && strcmp(op, "=") != 0) {
        /* pointer local += / -= : reuse the scaled value form */
        indent(c, ind);
        if (eexpr(c, e) != 0) return -1;
        gf(c, ";\n");
        return 0;
    }
    indent(c, ind);
    if (eexpr(c, t) != 0) return -1;
    gf(c, " %s ", op);
    if (eexpr_as(c, &t->type, e->b) != 0) return -1;
    gf(c, ";\n");
    return 0;
}

/* index expression: pointer -> SSBO read; shared/local array -> direct */
static int eindex(gctx *c, kfe_expr *e)
{
    kfe_expr *base = e->a;
    if (base && base->kind == E_VAR && base->sym >= 0 &&
        shared_index(c, base->sym) >= 0) {
        /* __shared__ array element: direct GLSL shared indexing */
        gf(c, "sh%d[", base->sym);
        if (eexpr(c, e->b) != 0) return -1;
        gf(c, "]");
        return 0;
    }
    if (base && base->kind == E_VAR && base->sym >= 0 &&
        base->sym < c->fn->nsyms && c->fn->syms[base->sym].is_array &&
        base->type.as != KFE_AS_LOCAL) {
        /* private local array: direct GLSL indexing */
        gf(c, "s%d[", base->sym);
        if (eexpr(c, e->b) != 0) return -1;
        gf(c, "]");
        return 0;
    }
    if (base && base->kind == E_FIELD && base->array_len > 0) {
        if (eexpr(c, base) != 0) return -1;
        gf(c, "[");
        if (eexpr(c, e->b) != 0) return -1;
        gf(c, "]");
        return 0;
    }
    if (base && base->type.pointer) {
        int b = ptr_binding(c, base);
        int sh = ptr_shref(c, base);
        kfe_type pt;
        const char *ba = c->ba_override;
        c->ba_override = NULL;   /* consumed by this read only */
        if (b < 0 && sh < 0) {
            kfe_expr *sub = base;
            if (base->kind == E_VAR && base->sym >= 0 &&
                base->sym < KFE_MAX_SYMS && c->sym_pinit[base->sym])
                sub = c->sym_pinit[base->sym];
            if (larr_sym(c, sub) >= 0 ||
                (sub->kind == E_FIELD && sub->array_len > 0)) {
                kfe_expr ix = *e; ix.a = sub;
                return eindex(c, &ix);
            }
            if (sub->kind == E_TERNARY &&
                larr_sym(c, sub->b) >= 0 && larr_sym(c, sub->c) >= 0) {
                kfe_expr ib = *e, ic = *e;
                ib.a = sub->b; ic.a = sub->c;
                gf(c, "(");
                if (econd(c, sub->a) != 0) return -1;
                gf(c, " ? ");
                if (eindex(c, &ib) != 0) return -1;
                gf(c, " : ");
                if (eindex(c, &ic) != 0) return -1;
                gf(c, ")");
                return 0;
            }
            DECLINE("pointer index with unknown buffer binding");
        }
        pt = base->type; pt.pointer = 0;
        return emit_ptr_read(c, b, base, e->b, pt, ba, sh);
    }
    if (base && base->kind == E_VAR) {
        char nm[24];
        sym_name(c, base, nm, sizeof nm);
        gf(c, "%s[", nm);
        if (eexpr(c, e->b) != 0) return -1;
        gf(c, "]");
        return 0;
    }
    DECLINE("unsupported index base");
}

/* ---- builtin calls ------------------------------------------------------- */
static int efn(gctx *c, kfe_expr *e, const char *name, int n)
{
    int wf = is_float_t(e->type), i;
    if (e->nargs < n) DECLINE("builtin arity");
    gf(c, "%s(", name);
    for (i = 0; i < n; i++) {
        if (i) gf(c, ", ");
        if (wf && !is_float_t(e->args[i]->type)) {
            char fn[16]; fcast_name(e->args[i]->type.vec, fn, sizeof fn);
            gf(c, "%s(", fn);
            if (eexpr(c, e->args[i]) != 0) return -1;
            gf(c, ")");
        } else if (eexpr(c, e->args[i]) != 0) return -1;
    }
    gf(c, ")");
    return 0;
}

static int efma(gctx *c, kfe_expr *e)
{
    int wf = is_float_t(e->type), i;
    if (e->nargs != 3) DECLINE("fma arity");
    gf(c, "__intrinsic_ffma(");
    for (i = 0; i < 3; i++) {
        if (i) gf(c, ", ");
        if (wf && !is_float_t(e->args[i]->type)) {
            char fn[16]; fcast_name(e->args[i]->type.vec, fn, sizeof fn);
            gf(c, "%s(", fn);
            if (eexpr(c, e->args[i]) != 0) return -1;
            gf(c, ")");
        } else if (eexpr(c, e->args[i]) != 0) return -1;
    }
    gf(c, ")");
    return 0;
}

/* make_floatN / make_intN / make_uintN -> vecN(...) constructor */
static int emake_vec(gctx *c, kfe_expr *e)
{
    char tn[24];
    int i;
    if (tname(c, &e->type, tn, sizeof tn) != 0) return -1;
    gf(c, "%s(", tn);
    for (i = 0; i < e->nargs; i++) {
        if (i) gf(c, ", ");
        if (eexpr(c, e->args[i]) != 0) return -1;
    }
    gf(c, ")");
    return 0;
}

/* CUDA built-in vector variables: threadIdx/blockIdx/blockDim/gridDim */
static int ecvar(gctx *c, kfe_expr *e)
{
    switch (e->cuda_builtin) {
    case KFE_CVAR_THREAD_IDX: gf(c, "gl_LocalInvocationID"); return 0;
    case KFE_CVAR_BLOCK_IDX:  gf(c, "gl_WorkGroupID"); return 0;
    case KFE_CVAR_BLOCK_DIM:
        /* Runtime blockDim: the launcher writes the requested CTA shape into
         * cb0[0x00], so blockDim must be a uniform the nv backend lowers to a
         * cb0 read -- gl_WorkGroupSize is constant-folded to the baked
         * local_size_x and miscomputes any launch with block != local_size. */
        c->block_dim_present = 1;
        gf(c, "uvec3(u_bdimx, u_bdimy, u_bdimz)");
        return 0;
    case KFE_CVAR_GRID_DIM:
        c->grid_dim_present = 1;
        gf(c, "uvec3(u_gdimx, u_gdimy, u_gdimz)");
        return 0;
    default: DECLINE("unknown CUDA builtin variable");
    }
}

static int ecall_builtin(gctx *c, kfe_expr *e)
{
    switch (e->builtin_id) {
    case BI_BARRIER:    gf(c, "barrier()"); return 0;
    case BI_THREADFENCE: gf(c, "memoryBarrierBuffer()"); return 0;
    case BI_FMA: case BI_MAD: return efma(c, e);
    case BI_MAKE_VEC:   return emake_vec(c, e);

    /* 1-arg float math */
    case BI_SQRT:   return efn(c, e, "sqrt", 1);
    case BI_RSQRT:  return efn(c, e, "inversesqrt", 1);
    case BI_FABS:   return efn(c, e, "abs", 1);
    case BI_FLOOR:  return efn(c, e, "floor", 1);
    case BI_CEIL:   return efn(c, e, "ceil", 1);
    case BI_ROUND:  return efn(c, e, "round", 1);
    case BI_TRUNC:  return efn(c, e, "trunc", 1);
    case BI_RINT:   return efn(c, e, "roundEven", 1);
    case BI_SIN:    return efn(c, e, "sin", 1);
    case BI_COS:    return efn(c, e, "cos", 1);
    case BI_TAN:    return efn(c, e, "tan", 1);
    case BI_ASIN:   return efn(c, e, "asin", 1);
    case BI_ACOS:   return efn(c, e, "acos", 1);
    case BI_ATAN:   return efn(c, e, "atan", 1);
    case BI_SINH:   return efn(c, e, "sinh", 1);
    case BI_COSH:   return efn(c, e, "cosh", 1);
    case BI_TANH:   return efn(c, e, "tanh", 1);
    case BI_EXP:    return efn(c, e, "__intrinsic_expf", 1);
    case BI_CLOCK:  return efn(c, e, "__intrinsic_clock", 0);
    case BI_EXP2:   return efn(c, e, "exp2", 1);
    case BI_EXP10:  /* exp10(x) = exp2(x * log2(10)) */
        if (e->nargs < 1) DECLINE("exp10 arity");
        gf(c, "exp2(");
        if (eexpr(c, e->args[0]) != 0) return -1;
        gf(c, " * 3.32192809489)");
        return 0;
    case BI_LOG:    return efn(c, e, "log", 1);
    case BI_LOG2:   return efn(c, e, "log2", 1);
    case BI_LOG10:  /* log10(x) = log2(x) / log2(10) */
        if (e->nargs < 1) DECLINE("log10 arity");
        gf(c, "(log2(");
        if (eexpr(c, e->args[0]) != 0) return -1;
        gf(c, ") * 0.30102999566)");
        return 0;
    case BI_SIGN:   return efn(c, e, "sign", 1);
    case BI_CBRT:   /* cbrt(x) = sign(x) * pow(abs(x), 1/3) */
        if (e->nargs < 1) DECLINE("cbrt arity");
        gf(c, "(sign(");
        if (eexpr(c, e->args[0]) != 0) return -1;
        gf(c, ") * pow(abs(");
        if (eexpr(c, e->args[0]) != 0) return -1;
        gf(c, "), 0.33333333333))");
        return 0;

    /* 2-arg math */
    case BI_FMIN: case BI_MIN: return efn(c, e, "min", 2);
    case BI_FMAX: case BI_MAX: return efn(c, e, "max", 2);
    case BI_POW: case BI_POWR: return efn(c, e, "pow", 2);
    case BI_ATAN2:  return efn(c, e, "atan", 2);
    case BI_STEP:   return efn(c, e, "step", 2);
    case BI_DOT:    return efn(c, e, "dot", 2);
    case BI_FDIV:   /* __fdividef(a,b) = a / b */
        if (e->nargs < 2) DECLINE("__fdividef arity");
        gf(c, "(");
        if (eexpr(c, e->args[0]) != 0) return -1;
        gf(c, " / ");
        if (eexpr(c, e->args[1]) != 0) return -1;
        gf(c, ")");
        return 0;
    case BI_FADD_RN: case BI_FSUB_RN: case BI_FMUL_RN:
        if (e->nargs < 2) DECLINE("__fadd_rn/__fsub_rn/__fmul_rn arity");
        gf(c, "(");
        if (eexpr(c, e->args[0]) != 0) return -1;
        gf(c, "%s",
           e->builtin_id == BI_FADD_RN ? " + " :
           e->builtin_id == BI_FSUB_RN ? " - " : " * ");
        if (eexpr(c, e->args[1]) != 0) return -1;
        gf(c, ")");
        return 0;
    case BI_UINT_AS_FLOAT:
        if (e->nargs < 1) DECLINE("__uint_as_float arity");
        gf(c, "uintBitsToFloat(");
        if (eexpr(c, e->args[0]) != 0) return -1;
        gf(c, ")");
        return 0;
    case BI_FLOAT_AS_UINT:
        if (e->nargs < 1) DECLINE("__float_as_uint arity");
        gf(c, "floatBitsToUint(");
        if (eexpr(c, e->args[0]) != 0) return -1;
        gf(c, ")");
        return 0;

    /* 3-arg */
    case BI_MIX:    return efn(c, e, "mix", 3);
    case BI_CLAMP:  return efn(c, e, "clamp", 3);

    /* __float2int_rn -> int(roundEven(x)) */
    case BI_F2I_RN:
        if (e->nargs < 1) DECLINE("__float2int_rn arity");
        gf(c, "int(roundEven(");
        if (eexpr(c, e->args[0]) != 0) return -1;
        gf(c, "))");
        return 0;

    /* fp16 conversion intrinsics: half is carried as a uint bit pattern */
    case BI_H2F:            /* __half2float(h) */
        if (e->nargs < 1) DECLINE("__half2float arity");
        gf(c, "unpackHalf2x16(");
        if (eexpr(c, e->args[0]) != 0) return -1;
        gf(c, ").x");
        return 0;
    case BI_USHORT_AS_HALF: /* bit reinterpret ushort -> half (uint bits) */
        if (e->nargs < 1) DECLINE("__ushort_as_half arity");
        return eexpr(c, e->args[0]);
    case BI_HALF_AS_USHORT:
        if (e->nargs < 1) DECLINE("__half_as_ushort arity");
        return eexpr(c, e->args[0]);
    case BI_F2H:            /* __float2half(f) -> uint bits via packHalf2x16 */
        if (e->nargs < 1) DECLINE("__float2half arity");
        gf(c, "packHalf2x16(vec2(");
        if (eexpr(c, e->args[0]) != 0) return -1;
        gf(c, ", 0.0))");
        return 0;

    /* warp shuffles: hardware subgroup shuffle (GL_KHR_shader_subgroup_shuffle).
     * A pure per-lane expression — no shared scratch or barrier, so it works
     * inside divergent control flow (grid-stride loops) where the old
     * shared+barrier emulation deadlocked. */
    case BI_SHFL: case BI_SHFL_XOR: case BI_SHFL_DOWN: case BI_SHFL_UP: {
        const char *fn = e->builtin_id == BI_SHFL ? "subgroupShuffle" :
                         e->builtin_id == BI_SHFL_XOR ? "subgroupShuffleXor" :
                         e->builtin_id == BI_SHFL_DOWN ? "subgroupShuffleDown" :
                         "subgroupShuffleUp";
        /* __shfl*_sync(mask, var, lane, width): mask and width are semantics,
         * not decoration.  GLSL subgroupShuffle* carries neither, so they are
         * checked here instead of silently dropped. */
        uint32_t mask, delta;
        if (e->nargs >= 4) {
            uint32_t width;
            if (const_u32(e->args[3], &width)) {
                if (width != 32)
                    DECLINE("shuffle width != 32 not implemented (warp_shuffle)");
            } else {
                c->shfl_drop |= 2;
            }
        }
        if (const_u32(e->args[0], &mask)) {
            if (mask != 0xffffffffu) {
                if (e->builtin_id != BI_SHFL_XOR ||
                    !const_u32(e->args[2], &delta) || !xor_within_mask(mask, delta))
                    DECLINE("partial shuffle mask not lowerable (warp_shuffle)");
            }
        } else {
            /* Runtime mask (e.g. a per-lane segment mask held in a variable):
             * the exchange cannot be proven at compile time.  Keep the plain
             * subgroup shuffle but declare the drop, so it is an accounted
             * gap rather than a silent semantic change. */
            c->shfl_drop |= 1;
        }
        gf(c, "%s(", fn);
        if (eexpr(c, e->args[1]) != 0) return -1;
        gf(c, ", uint(");
        if (eexpr(c, e->args[2]) != 0) return -1;
        gf(c, "))");
        return 0;
    }
    /* Warp-collective sub-byte MMA.  args 0..3 are the output lvalues,
     * args 4..10 the seven inputs (4 A fragment regs, 2 B, 1 C seed).
     * Desugared into the __intrinsic_imma GLSL builtin plus four component
     * stores; the GA10B backend lowers that intrinsic to IMMA. */
    case BI_IMMA: case BI_IMMA8: {
        static const char comp[4] = { 'x', 'y', 'z', 'w' };
        int i;
        if (!s_prmt)
            DECLINE("inline asm mma.sync not lowerable on this target");
        gf(c, "{ uvec4 _imma = %s(",
           e->builtin_id == BI_IMMA8 ? "__intrinsic_imma8" : "__intrinsic_imma");
        for (i = 0; i < 7; i++) {
            if (i) gf(c, ", ");
            gf(c, "uint(");
            if (eexpr(c, e->args[4+i]) != 0) return -1;
            gf(c, ")");
        }
        if (e->builtin_id == BI_IMMA8) {
            gf(c, ", uint(");
            if (eexpr(c, e->args[11]) != 0) return -1;
            gf(c, ")");
        }
        gf(c, "); ");
        for (i = 0; i < 4; i++) {
            char on[24];
            if (eexpr(c, e->args[i]) != 0) return -1;
            if (tname(c, &e->args[i]->type, on, sizeof on) != 0) return -1;
            gf(c, " = %s(_imma.%c); ", on, comp[i]);
        }
        gf(c, "}");
        return 0;
    }
    /* sm_121a block-scaled FP4 MMA.  args 0..3 are the float output lvalues,
     * args 4..15 the 12 inputs (A4, B2, C4 float, sfa, sfb). */
    case BI_OMMA: {
        static const char comp[4] = { 'x', 'y', 'z', 'w' };
        int i;
        if (!s_prmt)
            DECLINE("inline asm mma.sync not lowerable on this target");
        gf(c, "{ vec4 _omma = __intrinsic_omma(");
        for (i = 0; i < 12; i++) {
            if (i) gf(c, ", ");
            if (i >= 6 && i < 10) {
                gf(c, "float(");
                if (eexpr(c, e->args[4+i]) != 0) return -1;
                gf(c, ")");
            } else {
                gf(c, "uint(");
                if (eexpr(c, e->args[4+i]) != 0) return -1;
                gf(c, ")");
            }
        }
        gf(c, "); ");
        for (i = 0; i < 4; i++) {
            if (eexpr(c, e->args[i]) != 0) return -1;
            gf(c, " = _omma.%c; ", comp[i]);
        }
        gf(c, "}");
        return 0;
    }
    case BI_BYTE_PERM: {
        int i;
        if (s_prmt) {
            gf(c, "__intrinsic_prmt(");
        } else {
            c->uses_byte_perm = 1;
            gf(c, "kfe_byte_perm(");
        }
        for (i = 0; i < 3; i++) {
            if (i) gf(c, ", ");
            gf(c, "uint(");
            if (eexpr(c, e->args[i]) != 0) return -1;
            gf(c, ")");
        }
        gf(c, ")");
        return 0;
    }
    case BI_SYNCWARP: {
        /* __syncwarp(mask) converges the lanes in mask.  subgroupBarrier()
         * converges the whole subgroup, so it is only a faithful lowering for
         * the full mask (the default when the argument is omitted). */
        uint32_t m;
        if (e->nargs >= 1 && !const_u32(e->args[0], &m))
            DECLINE("syncwarp mask not a compile-time constant (warp_sync)");
        if (e->nargs >= 1 && m != 0xffffffffu)
            DECLINE("partial syncwarp mask not lowerable (warp_sync)");
        gf(c, "subgroupBarrier()");
        return 0;
    }
    case BI_DP4A: {
        int a_u, b_u, a_v4, b_v4, ret_u, swap_ab, ea_v4, eb_v4;
        kfe_expr *ea, *eb;
        const char *fn_nm;
        if (e->nargs < 3)
            DECLINE("dp4a arity");
        a_u = (e->args[0]->type.base == KFE_UINT ||
               e->args[0]->type.base == KFE_ULONG ||
               e->args[0]->type.base == KFE_USHORT ||
               e->args[0]->type.base == KFE_UCHAR);
        b_u = (e->args[1]->type.base == KFE_UINT ||
               e->args[1]->type.base == KFE_ULONG ||
               e->args[1]->type.base == KFE_USHORT ||
               e->args[1]->type.base == KFE_UCHAR);
        a_v4 = (e->args[0]->type.vec == 4);
        b_v4 = (e->args[1]->type.vec == 4);
        ret_u = (e->type.base == KFE_UINT);
        swap_ab = (a_u && !b_u);
        ea = swap_ab ? e->args[1] : e->args[0];
        eb = swap_ab ? e->args[0] : e->args[1];
        ea_v4 = swap_ab ? b_v4 : a_v4;
        eb_v4 = swap_ab ? a_v4 : b_v4;
        if (a_u && b_u) {
            c->dp4a_mask |= 2;
            fn_nm = "kfe_dp4a_uu";
        } else if (!a_u && !b_u) {
            c->dp4a_mask |= 1;
            fn_nm = "kfe_dp4a_ss";
        } else {
            c->dp4a_mask |= 4;
            fn_nm = "kfe_dp4a_su";
        }
        if (a_v4 || b_v4)
            c->dp4a_mask |= 8;

        gf(c, "%s(%s(", ret_u ? "uint" : "int", fn_nm);
        if (ea_v4) {
            gf(c, "kfe_pack_b4(uvec4(");
            if (eexpr(c, ea) != 0) return -1;
            gf(c, "))");
        } else {
            gf(c, "uint(");
            if (eexpr(c, ea) != 0) return -1;
            gf(c, ")");
        }
        gf(c, ", ");
        if (eb_v4) {
            gf(c, "kfe_pack_b4(uvec4(");
            if (eexpr(c, eb) != 0) return -1;
            gf(c, "))");
        } else {
            gf(c, "uint(");
            if (eexpr(c, eb) != 0) return -1;
            gf(c, ")");
        }
        gf(c, ", %s(", (a_u && b_u) ? "uint" : "int");
        if (eexpr(c, e->args[2]) != 0) return -1;
        gf(c, ")))");
        return 0;
    }

    case BI_ATOMIC_ADD: case BI_ATOMIC_MIN: case BI_ATOMIC_MAX: {
        /* Integer SSBO atomics.  The backend lowers nir ssbo_atomic (iadd /
         * umin / umax); float atomics have no encoder, so they are declined. */
        kfe_expr *p = e->args[0], *base, *index = NULL;
        int b, sh;
        kfe_type pt;
        const char *fn = e->builtin_id == BI_ATOMIC_ADD ? "atomicAdd" :
                         e->builtin_id == BI_ATOMIC_MIN ? "atomicMin" :
                         "atomicMax";
        if (e->nargs < 2) DECLINE("atomic arity");
        while (p && p->kind == E_CAST) p = p->a;
        if (p && p->kind == E_UNOP && p->op == OP_ADDR && p->a &&
            p->a->kind == E_INDEX) {
            base = p->a->a; index = p->a->b;
        } else if (p && p->kind == E_BINOP && p->op == OP_ADD &&
                   p->a && p->a->type.pointer) {
            base = p->a; index = p->b;
        } else if (p && p->type.pointer) {
            base = p;
        } else {
            DECLINE("atomic target is not a buffer pointer (atomics)");
        }
        b = ptr_binding(c, base);
        sh = ptr_shref(c, base);
        if (b < 0 || sh >= 0)
            DECLINE("atomic needs a global buffer target (atomics)");
        pt = base->type; pt.pointer = 0;
        if (pt.vec != 1 || (pt.base != KFE_INT && pt.base != KFE_UINT))
            DECLINE("only 32-bit integer atomics implemented (atomics)");
        if (c->ssbo_elem[b] != KMETA_ELEM_INT &&
            c->ssbo_elem[b] != KMETA_ELEM_UINT)
            DECLINE("atomic on a non-word buffer (atomics)");
        {
            int esz = type_bytes(&pt);
            gf(c, "%s(b%d[(", fn, b);
            if (emit_ba(c, base, index, esz) != 0) return -1;
            gf(c, ") / 4u], ");
            if (eexpr_as(c, &pt, e->args[1]) != 0) return -1;
            gf(c, ")");
        }
        return 0;
    }
    case BI_PRINTF:
        DECLINE("device printf not implemented (printf)");
    default:
        DECLINE("unsupported CUDA builtin");
    }
}

/* ---- operators ----------------------------------------------------------- */
static int eunop(gctx *c, kfe_expr *e)
{
    switch (e->op) {
    case OP_NEG:  gf(c, "(-"); if (eexpr(c, e->a) != 0) return -1; gf(c, ")"); return 0;
    case OP_LNOT: gf(c, "(!"); if (econd(c, e->a) != 0) return -1; gf(c, ")"); return 0;
    case OP_BNOT:
        if (is_float_t(e->a->type)) DECLINE("~ on float");
        gf(c, "(~"); if (eexpr(c, e->a) != 0) return -1; gf(c, ")"); return 0;
    case OP_PRE_INC: gf(c, "(++"); if (eexpr(c, e->a) != 0) return -1; gf(c, ")"); return 0;
    case OP_PRE_DEC: gf(c, "(--"); if (eexpr(c, e->a) != 0) return -1; gf(c, ")"); return 0;
    case OP_DEREF: {  /* *p : read pointee at byte offset p (index 0) */
        int b, sh;
        kfe_type pt;
        if (e->a && e->a->kind == E_VAR && e->a->sym >= 0 &&
            e->a->sym < KFE_MAX_SYMS && c->sym_alias[e->a->sym] >= 0) {
            gf(c, "s%d", c->sym_alias[e->a->sym]);
            return 0;
        }
        b = ptr_binding(c, e->a);
        sh = ptr_shref(c, e->a);
        if (b < 0 && sh < 0) DECLINE("deref of unknown buffer");
        pt = e->a->type; pt.pointer = 0;
        return emit_ptr_read(c, b, e->a, NULL, pt, NULL, sh);
    }
    case OP_ADDR:   DECLINE("address-of (handled by inlining)");
    default:       DECLINE("unsupported unary operator");
    }
}

static int epostop(gctx *c, kfe_expr *e)
{
    switch (e->op) {
    case OP_POST_INC: if (eexpr(c, e->a) != 0) return -1; gf(c, "++"); return 0;
    case OP_POST_DEC: if (eexpr(c, e->a) != 0) return -1; gf(c, "--"); return 0;
    default:          DECLINE("unsupported postfix operator");
    }
}

static const char *assign_op(kfe_op op)
{
    switch (op) {
    case OP_ASSIGN:  return "=";
    case OP_ADD_ASG: return "+=";
    case OP_SUB_ASG: return "-=";
    case OP_MUL_ASG: return "*=";
    case OP_DIV_ASG: return "/=";
    case OP_MOD_ASG: return "%=";
    case OP_BAND_ASG:return "&=";
    case OP_BOR_ASG: return "|=";
    case OP_BXOR_ASG:return "^=";
    case OP_SHL_ASG: return "<<=";
    case OP_SHR_ASG: return ">>=";
    default:         return NULL;
    }
}

static int ebinop(gctx *c, kfe_expr *e)
{
    switch (e->op) {
    case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: {
        const char *o = (e->op == OP_ADD) ? "+" : (e->op == OP_SUB) ? "-" :
                        (e->op == OP_MUL) ? "*" : "/";
        int kind;
        /* pointer arithmetic produces a pointer, not a value */
        if (e->type.pointer) return emit_ptr(c, e);
        kind = base_vkind(e->type.base);
        gf(c, "(");
        if (eexpr_kind(c, e->a, kind) != 0) return -1;
        gf(c, " %s ", o);
        if (eexpr_kind(c, e->b, kind) != 0) return -1;
        gf(c, ")");
        return 0;
    }
    case OP_MOD:
        if (is_float_t(e->type)) {
            gf(c, "mod(");
            if (eexpr_kind(c, e->a, VK_FLOAT) != 0) return -1;
            gf(c, ", ");
            if (eexpr_kind(c, e->b, VK_FLOAT) != 0) return -1;
            gf(c, ")");
        } else {
            int kind = base_vkind(e->type.base);
            int signed_scalar = kind == VK_INT && e->type.vec == 1;
            gf(c, signed_scalar ? "kfe_srem(" : "(");
            if (eexpr_kind(c, e->a, kind) != 0) return -1;
            gf(c, signed_scalar ? ", " : " %% ");
            if (eexpr_kind(c, e->b, kind) != 0) return -1;
            gf(c, ")");
        }
        return 0;
    case OP_EQ: case OP_NE: case OP_LT: case OP_LE: case OP_GT: case OP_GE: {
        const char *o = (e->op == OP_EQ) ? "==" : (e->op == OP_NE) ? "!=" :
                        (e->op == OP_LT) ? "<"  : (e->op == OP_LE) ? "<=" :
                        (e->op == OP_GT) ? ">"  : ">=";
        if (e->a->type.pointer || e->b->type.pointer) {
            kfe_expr *p = e->a, *o = e->b;
            if (is_null_const(p)) { p = e->b; o = e->a; }
            if (e->op != OP_EQ && e->op != OP_NE)
                DECLINE("ordered comparison on pointers");
            if (!is_null_const(o))
                DECLINE("pointer comparison against non-null value");
            if (is_null_const(p)) {
                gf(c, e->op == OP_EQ ? "true" : "false");
                return 0;
            }
            if (e->op == OP_EQ) gf(c, "(!");
            if (emit_ptr_nonnull(c, p) != 0) return -1;
            if (e->op == OP_EQ) gf(c, ")");
            return 0;
        }
        {
            /* compare at the C common kind (float > uint > int) */
            int kind;
            if (is_float_t(e->a->type) || is_float_t(e->b->type)) kind = VK_FLOAT;
            else if (base_vkind(e->a->type.base) == VK_UINT ||
                     base_vkind(e->b->type.base) == VK_UINT) kind = VK_UINT;
            else kind = VK_INT;
            gf(c, "(");
            if (eexpr_kind(c, e->a, kind) != 0) return -1;
            gf(c, " %s ", o);
            if (eexpr_kind(c, e->b, kind) != 0) return -1;
            gf(c, ")");
        }
        return 0;
    }
    case OP_LAND: case OP_LOR: {
        const char *o = (e->op == OP_LAND) ? "&&" : "||";
        gf(c, "(");
        if (econd(c, e->a) != 0) return -1;
        gf(c, " %s ", o);
        if (econd(c, e->b) != 0) return -1;
        gf(c, ")");
        return 0;
    }
    case OP_BAND: case OP_BOR: case OP_BXOR: case OP_SHL: case OP_SHR: {
        if (e->op == OP_BAND) {
            kfe_expr *p = e->a, *m = e->b;
            if (p->kind != E_CAST && m->kind == E_CAST) {
                kfe_expr *t = p; p = m; m = t;
            }
            /* 16-byte alignment probes fold to zero, but packed loaders need
             * the real low address bits for 1/2-byte alignment. */
            if (p->kind == E_CAST && p->a && p->a->type.pointer &&
                m->kind == E_CONST_INT && (m->li == 1 || m->li == 2)) {
                gf(c, "(");
                if (emit_ptr(c, p->a) != 0) return -1;
                gf(c, " & %du)", (unsigned)m->li);
                return 0;
            }
        }
        const char *o = (e->op == OP_BAND) ? "&" : (e->op == OP_BOR) ? "|" :
                        (e->op == OP_BXOR) ? "^" : (e->op == OP_SHL) ? "<<" : ">>";
        int kind;
        if (is_float_t(e->a->type) || is_float_t(e->b->type))
            DECLINE("bitwise operator on float");
        /* shifts take the left operand's kind (e->type is the promoted LHS);
         * other bitwise ops take the C common integer kind */
        kind = base_vkind(e->type.base);
        gf(c, "(");
        if (eexpr_kind(c, e->a, kind) != 0) return -1;
        gf(c, " %s ", o);
        if (eexpr_kind(c, e->b, kind) != 0) return -1;
        gf(c, ")");
        return 0;
    }
    default:
        DECLINE("unsupported binary operator");
    }
}

/* ---- expressions --------------------------------------------------------- */
static int eexpr(gctx *c, kfe_expr *e)
{
    if (c->declined) return -1;
    if (!e) DECLINE("empty expression");

    switch (e->kind) {
    case E_CONST_INT:   eintlit(c, e); return 0;
    case E_CONST_FLOAT:
        if (s_fp64 && e->type.base == KFE_DOUBLE) edoublelit(c, e->ld);
        else efloatlit(c, e->ld);
        return 0;

    case E_VAR:
        if (e->cuda_builtin != KFE_CVAR_NONE) return ecvar(c, e);
        if (e->is_global) DECLINE("program-scope global variable");
        if (e->type.pointer) return emit_ptr(c, e);
        {
            char nm[24]; sym_name(c, e, nm, sizeof nm);
            gf(c, "%s", nm);
        }
        return 0;

    case E_INDEX:
        return eindex(c, e);

    case E_SWIZZLE: {
        static const char comp[4] = { 'x', 'y', 'z', 'w' };
        int i;
        if (eexpr(c, e->a) != 0) return -1;
        gf(c, ".");
        /* parser stores component indices (0..3), not letters */
        for (i = 0; i < e->nswiz && i < 4; i++) {
            int idx = (unsigned char)e->swizzle[i];
            if (idx > 3) DECLINE("bad swizzle component");
            gf(c, "%c", comp[idx]);
        }
        return 0;
    }
    case E_FIELD:
        return efield(c, e);

    case E_COMPOUND: {
        char tn[24]; int i;
        if (tname(c, &e->type, tn, sizeof tn) != 0) return -1;
        gf(c, "%s(", tn);
        for (i = 0; i < e->ninit; i++) {
            if (i) gf(c, ", ");
            if (eexpr(c, e->init[i]) != 0) return -1;
        }
        gf(c, ")");
        return 0;
    }
    case E_CAST: {
        char tn[24];
        if (e->type.pointer) return emit_ptr(c, e);
        /* pointer -> integer cast: alignment probe, emit 0 */
        if (e->a && e->a->type.pointer && !e->type.pointer) {
            gf(c, "0u"); return 0;
        }
        if (tname(c, &e->type, tn, sizeof tn) != 0) return -1;
        gf(c, "%s(", tn);
        if (eexpr(c, e->a) != 0) return -1;
        gf(c, ")");
        return 0;
    }
    case E_TERNARY: {
        /* both branches must share one GLSL type: coerce to the common
         * kind (float > uint > int > bool), matching ternary_kind */
        int kind = ternary_kind(c, e);
        gf(c, "(");
        if (econd(c, e->a) != 0) return -1;
        gf(c, " ? ");
        if (eexpr_kind(c, e->b, kind) != 0) return -1;
        gf(c, " : ");
        if (eexpr_kind(c, e->c, kind) != 0) return -1;
        gf(c, ")");
        return 0;
    }

    case E_UNOP:   return eunop(c, e);
    case E_POSTOP: return epostop(c, e);
    case E_ASSIGN: {
        /* assignment used as a value (for-inc, chained init): scalar locals
         * map straight onto GLSL assignment expressions; pointer locals are
         * uint byte offsets, so +/- must scale by the pointee size. */
        const char *op = assign_op(e->op);
        kfe_expr *t = e->a;
        char nm[24];
        if (!op) DECLINE("unsupported assignment operator");
        if (t && t->kind == E_INDEX && t->a && t->a->kind == E_VAR &&
            t->a->sym >= 0 && t->a->sym < c->fn->nsyms &&
            c->fn->syms[t->a->sym].is_array && !t->type.pointer) {
            /* chained array-element assignment used as a value: (a[i] = v) */
            const char *pre = shared_index(c, t->a->sym) >= 0 ? "sh" : "s";
            gf(c, "(%s%d[", pre, t->a->sym);
            if (eexpr(c, t->b) != 0) return -1;
            gf(c, "] %s ", op);
            if (eexpr_as(c, &t->type, e->b) != 0) return -1;
            gf(c, ")");
            return 0;
        }
        if (!t || t->kind != E_VAR || is_param(c, t->sym))
            DECLINE("assignment as value (extension section)");
        if (t->sym >= 0 && t->sym < KFE_MAX_SYMS) {
            int ru = expr_unif(c, e->b);
            if (ru < c->sym_unif[t->sym]) c->sym_unif[t->sym] = ru;
        }
        sym_name(c, t, nm, sizeof nm);
        if (t->type.pointer) {
            kfe_type pt = t->type;
            int esz;
            pt.pointer = 0;
            esz = type_bytes(&pt);
            if (esz < 1) esz = 1;
            if (!strcmp(op, "=")) {
                gf(c, "(%s = ", nm);
                if (emit_ptr(c, e->b) != 0) return -1;
                gf(c, ")");
                return 0;
            }
            if (!strcmp(op, "+=") || !strcmp(op, "-=")) {
                gf(c, "(%s = (%s %s (uint(", nm, nm, op);
                if (eexpr(c, e->b) != 0) return -1;
                gf(c, ") * %du)))", esz);
                return 0;
            }
            DECLINE("compound assign to pointer local");
        }
        gf(c, "(%s %s ", nm, op);
        if (eexpr_as(c, &t->type, e->b) != 0) return -1;
        gf(c, ")");
        return 0;
    }
    case E_BINOP:  return ebinop(c, e);

    case E_CALL:
        if (e->is_builtin) return ecall_builtin(c, e);
        /* Device-side allocation and dynamic parallelism are out of scope this
         * period: hard-diagnose with the capability they need, so the refusal
         * is registered rather than a generic parse complaint. */
        if (is_alloc_name(e->name))
            DECLINE("device-side allocation not implemented (device_malloc)");
        DECLINE("device function call (extension section)");

    default:
        DECLINE("unsupported expression");
    }
}

/* ---- conditions ---------------------------------------------------------- */
static int glsl_scalar_bool(kfe_expr *e)
{
    if (!e || e->type.vec != 1) return 0;
    if (e->type.base == KFE_BOOL) return 1;
    if (e->kind == E_BINOP) {
        switch (e->op) {
        case OP_EQ: case OP_NE: case OP_LT: case OP_LE: case OP_GT: case OP_GE:
        case OP_LAND: case OP_LOR:
            return 1;
        default: return 0;
        }
    }
    if (e->kind == E_UNOP && e->op == OP_LNOT) return 1;
    return 0;
}
static int econd(gctx *c, kfe_expr *e)
{
    if (!e) DECLINE("empty condition");
    if (glsl_scalar_bool(e)) return eexpr(c, e);
    if (e->type.pointer) return emit_ptr_nonnull(c, e);
    if (e->type.vec != 1) DECLINE("vector condition");
    gf(c, "(");
    if (eexpr(c, e) != 0) return -1;
    if (is_float_t(e->type)) gf(c, " != 0.0)");
    else if (glsl_vkind(c, e) == VK_UINT) gf(c, " != 0u)");
    else                     gf(c, " != 0)");
    return 0;
}

/* ---- GLSL value-kind casts ------------------------------------------------ */
/* GLSL ES implicit conversions are one-way (int->uint->float; bool converts
 * to nothing implicitly).  Track the possible GLSL scalar kinds of an
 * expression and wrap an explicit constructor cast where an initializer or
 * assignment would otherwise be ill-typed: mesa rejects `int v = <bool>`
 * and uint->int even though the tree-walking interpreters accept them. */
static int base_vkind(kfe_base b)
{
    switch (b) {
    case KFE_BOOL: return VK_BOOL;
    case KFE_DOUBLE: return s_fp64 ? VK_DOUBLE : VK_FLOAT;
    case KFE_FLOAT: case KFE_HALF: return VK_FLOAT;
    case KFE_UINT: case KFE_ULONG: case KFE_USHORT: case KFE_UCHAR:
    case KFE_SIZE_T: return VK_UINT;
    default: return VK_INT;
    }
}

static int glsl_vkind(gctx *c, kfe_expr *e)
{
    int ub;
    if (!e) return VK_INT;
    if (glsl_scalar_bool(e)) return VK_BOOL;
    switch (e->kind) {
    case E_CONST_INT:
        ub = (e->type.base == KFE_UINT || e->type.base == KFE_ULONG ||
              e->type.base == KFE_SIZE_T || e->type.base == KFE_USHORT ||
              e->type.base == KFE_UCHAR);
        return ub ? VK_UINT : VK_INT;
    case E_VAR:
        if (e->cuda_builtin != KFE_CVAR_NONE) return VK_UINT;
        if (e->type.pointer) return VK_UINT;   /* byte offset */
        return base_vkind(e->type.base);
    case E_SWIZZLE: return glsl_vkind(c, e->a);
    case E_CAST:
        if (e->a && e->a->type.pointer && !e->type.pointer) return VK_UINT;
        return base_vkind(e->type.base);
    case E_BINOP:
        /* ebinop coerces both operands to the result kind, so the emitted
         * value has that definite kind (pointer arithmetic yields a uint
         * byte offset). */
        if (e->type.pointer) return VK_UINT;
        return base_vkind(e->type.base);
    case E_UNOP: case E_POSTOP: return glsl_vkind(c, e->a);
    case E_ASSIGN: return glsl_vkind(c, e->a);
    case E_TERNARY: return ternary_kind(c, e);
    default:
        return base_vkind(e->type.base);
    }
}

/* definite GLSL kind of a ternary result: the common kind of both branches
 * (float > uint > int > bool); pointer ternaries yield uint byte offsets */
static int ternary_kind(gctx *c, kfe_expr *e)
{
    int k;
    if (e->type.pointer) return VK_UINT;
    k = glsl_vkind(c, e->b) | glsl_vkind(c, e->c);
    if (k & VK_FLOAT) return VK_FLOAT;
    if (k & VK_UINT)  return VK_UINT;
    if (k & VK_INT)   return VK_INT;
    return VK_BOOL;
}

/* emit `e` coerced to GLSL scalar kind `kind` (VK_*): wrap an explicit
 * constructor where the operand's emitted kind differs from the target.
 * Integer literals adapt by suffix / float form instead of a cast.  The
 * operand keeps its own vector width (GLSL splats scalars in mixed ops). */
static int eexpr_kind(gctx *c, kfe_expr *e, int kind)
{
    int sk = glsl_vkind(c, e);
    if (sk == kind) return eexpr(c, e);
    if (e->kind == E_CONST_INT) {
        if (kind == VK_UINT && e->li >= 0) { gf(c, "%lluu", e->li); return 0; }
        if (kind == VK_FLOAT) { efloatlit(c, (double)e->li); return 0; }
        if (kind == VK_DOUBLE) { edoublelit(c, (double)e->li); return 0; }
    }
    {
        kfe_type t; char tn[24];
        memset(&t, 0, sizeof t);
        t.vec = e->type.vec;
        t.base = (kind == VK_DOUBLE) ? KFE_DOUBLE :
                 (kind == VK_FLOAT) ? KFE_FLOAT : (kind == VK_UINT) ? KFE_UINT :
                 (kind == VK_BOOL)  ? KFE_BOOL  : KFE_INT;
        if (tname(c, &t, tn, sizeof tn) != 0) return -1;
        gf(c, "%s(", tn);
        if (eexpr(c, e) != 0) return -1;
        gf(c, ")");
    }
    return 0;
}

/* emit `e` converted to scalar destination type dst: explicit constructor
 * cast whenever the emitted GLSL kind differs.  mesa rejects cross-kind
 * initializers/assignments (even int->uint/float, which the spec allows
 * implicitly in expressions), so every mismatch gets a constructor. */
static int eexpr_as(gctx *c, const kfe_type *dst, kfe_expr *e)
{
    if (dst->vec == 1 && !dst->pointer && e && e->type.vec == 1) {
        int dk = base_vkind(dst->base);
        if (glsl_vkind(c, e) != dk)
            return eexpr_kind(c, e, dk);
    }
    return eexpr(c, e);
}

/* ---- statements ---------------------------------------------------------- */
static int edecl_hdr(gctx *c, kfe_stmt *s)
{
    char tn[24];
    if (s->type.pointer) {
        int ternary = 0;
        /* pointer local: uint byte offset */
        if (s->init && s->init->kind == E_TERNARY &&
            s->sym >= 0 && s->sym < KFE_MAX_SYMS) {
            int bt = ptr_binding(c, s->init->b);
            int bf = ptr_binding(c, s->init->c);
            if (bt >= 0 && bf >= 0 && bt != bf) {
                c->sym_blist[s->sym][0] = bf;
                c->sym_blist[s->sym][1] = bt;
                c->sym_nbl[s->sym] = 2;
                ternary = 1;
                gf(c, "uint bs%d = (", s->sym);
                if (econd(c, s->init->a) != 0) return -1;
                gf(c, ") ? 1u : 0u;\n");
            }
        }
        if (!ternary) gf(c, "uint bs%d = 0u;\n", s->sym);
        indent(c, c->cur_ind);
        gf(c, "uint s%d", s->sym);
        if (s->init) {
            int b = ptr_binding(c, s->init);
            int sh = ptr_shref(c, s->init);
            gf(c, " = ");
            if (emit_ptr(c, s->init) != 0) return -1;
            if (s->sym >= 0 && s->sym < KFE_MAX_SYMS) {
                c->sym_binding[s->sym] = b;
                c->sym_shref[s->sym] = sh;
            c->sym_pinit[s->sym] = s->init;
                c->sym_isnull[s->sym] = ptr_is_null(c, s->init);
                if (!ternary) bind_record(c, s->sym, b);
            }
        } else {
            gf(c, " = 0u");
        }
        record_decl_unif(c, s);
        return 0;
    }
    if (s->is_array) {
        /* private local array: plain GLSL array (dynamic indexing is legal) */
        if (s->init) DECLINE("local array initializer");
        if (tname(c, &s->type, tn, sizeof tn) != 0) return -1;
        gf(c, "%s s%d[%d]", tn, s->sym, s->array_len);
        record_decl_unif(c, s);
        return 0;
    }
    if (tname(c, &s->type, tn, sizeof tn) != 0) return -1;
    gf(c, "%s s%d", tn, s->sym);
    if (s->init) {
        gf(c, " = ");
        if (eexpr_as(c, &s->type, s->init) != 0) return -1;
    }
    record_decl_unif(c, s);
    return 0;
}

static int ebody(gctx *c, kfe_stmt *b, int ind)
{
    if (!b) { indent(c, ind); gf(c, "{\n"); indent(c, ind); gf(c, "}\n"); return 0; }
    if (b->kind == S_BLOCK) return estmt(c, b, ind);
    indent(c, ind); gf(c, "{\n");
    if (estmt(c, b, ind + 1) != 0) return -1;
    indent(c, ind); gf(c, "}\n");
    return 0;
}

/* for-loop header (init; cond; inc) as one line; shared by the normal and
 * predicated emission paths (loop control stays unconditional) */
static int efor_hdr(gctx *c, kfe_stmt *s, int ind)
{
    indent(c, ind); gf(c, "for (");
    if (s->sinit) {
        if (s->sinit->kind == S_DECL) {
            if (edecl_hdr(c, s->sinit) != 0) return -1;
        } else if (s->sinit->kind == S_EXPR && s->sinit->expr) {
            if (eexpr(c, s->sinit->expr) != 0) return -1;
        } else DECLINE("unsupported for-init");
    }
    gf(c, "; ");
    if (s->scond && econd(c, s->scond) != 0) return -1;
    gf(c, "; ");
    if (s->sinc && eexpr(c, s->sinc) != 0) return -1;
    gf(c, ")\n");
    return 0;
}

static int estmt(gctx *c, kfe_stmt *s, int ind)
{
    if (c->declined) return -1;
    if (!s) return 0;
    c->cur_ind = ind;
    if (hoist_stmt(c, s) != 0) return -1;
    if (c->pred_sym >= 0) {
        int handled = 0;
        if (pred_stmt(c, s, ind, &handled) != 0) return -1;
        if (handled) return 0;
    }
    switch (s->kind) {
    case S_BLOCK: {
        int i, all_decl = s->nbody > 0;
        /* a multi-declarator statement (int a = .., b = ..;) is wrapped in a
         * synthetic block by the parser without a real scope: emit it flat so
         * the names stay visible to following statements. */
        for (i = 0; i < s->nbody; i++)
            if (s->body[i]->kind != S_DECL) { all_decl = 0; break; }
        if (all_decl) {
            for (i = 0; i < s->nbody; i++)
                if (estmt(c, s->body[i], ind) != 0) return -1;
            return 0;
        }
        indent(c, ind); gf(c, "{\n");
        for (i = 0; i < s->nbody; i++)
            if (estmt(c, s->body[i], ind + 1) != 0) return -1;
        indent(c, ind); gf(c, "}\n");
        return 0;
    }
    case S_DECL:
        /* __shared__ arrays are emitted in the prologue; skip here */
        /* local array with a compound initializer: the prologue only emits
         * the declaration, so emit the per-element stores here. */
        if (s->is_array && s->init && s->init->kind == E_COMPOUND &&
            s->init->ninit == s->array_len && s->array_len > 0) {
            char tn[24];
            int k, sy = s->sym;
            const char *pre = "s";
            if (shared_index(c, sy) >= 0) pre = "sh";
            if (tname(c, &s->type, tn, sizeof tn) != 0) return -1;
            if (s->type.as != KFE_AS_LOCAL || shared_index(c, sy) >= 0) {
                indent(c, ind);
                gf(c, "%s %s%d[%d];\n", tn, pre, sy, s->array_len);
            }
            for (k = 0; k < s->array_len; k++) {
                indent(c, ind);
                gf(c, "%s%d[%d] = ", pre, sy, k);
                if (eexpr_as(c, &s->type, s->init->init[k]) != 0) return -1;
                gf(c, ";\n");
            }
            if (sy >= 0 && sy < KFE_MAX_SYMS) c->fn->syms[sy].is_array = 1;
            record_decl_unif(c, s);
            return 0;
        }
        if (s->type.as == KFE_AS_LOCAL && s->is_array) return 0;
        /* union local lowers to a single uint bit-pattern variable */
        if (s->type.str && s->type.str->is_union) {
            indent(c, ind);
            gf(c, "uint s%d = 0u;\n", s->sym);
            return 0;
        }
        /* multi-use pointer read as initializer (float4 / byte buffers): the
         * byte address is re-emitted per component, so hoist it once. */
        if (s->init && s->init->kind == E_INDEX && s->init->a &&
            s->init->a->type.pointer && ptr_shref(c, s->init->a) < 0) {
            kfe_expr *pe = s->init;
            kfe_type pt = pe->a->type;
            int b = ptr_binding(c, pe->a);
            pt.pointer = 0;
            if (b >= 0 && ((pt.base == KFE_FLOAT && pt.vec == 4) ||
                           c->ssbo_elem[b] == KMETA_ELEM_UINT8 ||
                           c->ssbo_elem[b] == KMETA_ELEM_UINT16)) {
                char ba[24];
                int wi = type_bytes(&pt) == 4 && ptr_align4(c, pe->a, 0);
                indent(c, ind);
                snprintf(ba, sizeof ba, "t%d", c->next_tmp++);
                gf(c, "uint %s = ", ba);
                if (wi) {
                    if (emit_wi(c, pe->a, pe->b) != 0) return -1;
                } else if (emit_ba(c, pe->a, pe->b, type_bytes(&pt)) != 0) return -1;
                gf(c, ";\n");
                indent(c, ind);
                c->ba_override = ba;
                c->wi_override = wi;
                if (edecl_hdr(c, s) != 0) { c->ba_override = NULL; c->wi_override = 0; return -1; }
                c->ba_override = NULL;
                c->wi_override = 0;
                gf(c, ";\n");
                return 0;
            }
        }
        if (s->sym >= 0 && s->sym < KFE_MAX_SYMS && s->is_array)
            c->fn->syms[s->sym].is_array = 1;
        if (s->type.str && !s->type.str->is_union && s->init &&
            s->init->kind == E_VAR && s->init->sym >= 0 &&
            s->init->sym < KFE_MAX_SYMS && s->sym >= 0 &&
            s->sym < KFE_MAX_SYMS) {
            int q;
            for (q = 0; q < 8; q++)
                c->fbind[s->sym][q] = c->fbind[s->init->sym][q];
        }
        if (s->type.pointer && s->init && s->sym >= 0 &&
            s->sym < KFE_MAX_SYMS)
            c->sym_pinit[s->sym] = s->init;
        /* scalar local init: keep the defining expr so ptr_align4 can follow
         * a byte-offset local (e.g. `uint32_t p = (...) * 4u`) to its aligned
         * initializer; cleared again on any reassignment */
        if (!s->type.pointer && !s->is_array && !s->type.str &&
            s->type.vec <= 1 && s->init && s->sym >= 0 &&
            s->sym < KFE_MAX_SYMS)
            c->sym_vinit[s->sym] = s->init;
        indent(c, ind);
        if (edecl_hdr(c, s) != 0) return -1;
        gf(c, ";\n");
        return 0;
    case S_EXPR:
        if (!s->expr) return 0;
        /* (void)expr; discard statement has no device effect */
        if (s->expr->kind == E_CAST && s->expr->type.base == KFE_VOID)
            return 0;
        if (s->expr->kind == E_ASSIGN)
            return eassign_stmt(c, s->expr, ind);
        indent(c, ind);
        if (eexpr(c, s->expr) != 0) return -1;
        gf(c, ";\n");
        return 0;
    case S_IF: {
        int cs_v = cond_static(c, s->cond);
        if (cs_v == 0) {
            if (s->elseb) return estmt(c, s->elseb, ind);
            return 0;
        }
        if (cs_v == 1) return estmt(c, s->thenb, ind);
        int ul = expr_unif(c, s->cond);
        int shfl = stmt_flow_flags(c->prog, s->thenb, 0, 1) ||
                   stmt_flow_flags(c->prog, s->elseb, 0, 1);
        int barr = stmt_flow_flags(c->prog, s->thenb, 0, 2) ||
                   stmt_flow_flags(c->prog, s->elseb, 0, 2);
        if (barr && ul < UNIF_WG) DECLINE("barrier in non-uniform flow");
        if ((stmt_flow_flags(c->prog, s->thenb, 0, 4) ||
             stmt_flow_flags(c->prog, s->elseb, 0, 4)) && ul < UNIF_WARP)
            DECLINE("syncwarp in non-warp-uniform flow (warp_sync)");
        if (shfl && ul == UNIF_DIV) {
            if (!div_shfl_ok()) DECLINE("shuffle in divergent flow");
            c->div_shfl = 1;
        }
        if (shfl && ul == UNIF_WARP) return estmt_ifconv(c, s, ind);
        indent(c, ind); gf(c, "if (");
        if (econd(c, s->cond) != 0) return -1;
        gf(c, ")\n");
        if (ul == UNIF_DIV) c->nifguard++;
        if (ebody(c, s->thenb, ind) != 0) {
            if (ul == UNIF_DIV) c->nifguard--;
            return -1;
        }
        if (s->elseb) {
            indent(c, ind); gf(c, "else\n");
            if (ebody(c, s->elseb, ind) != 0) {
                if (ul == UNIF_DIV) c->nifguard--;
                return -1;
            }
        }
        if (ul == UNIF_DIV) c->nifguard--;
        return 0;
    }
    case S_FOR:
        if (efor_hdr(c, s, ind) != 0) return -1;
        return ebody(c, s->sbody, ind);
    case S_WHILE:
        indent(c, ind); gf(c, "while (");
        if (econd(c, s->cond) != 0) return -1;
        gf(c, ")\n");
        if (ebody(c, s->thenb, ind) != 0) return -1;
        return 0;
    case S_DOWHILE:
        indent(c, ind); gf(c, "do\n");
        if (ebody(c, s->thenb, ind) != 0) return -1;
        indent(c, ind);
        if (s->cond && s->cond->kind == E_CONST_INT && s->cond->li == 0) {
            gf(c, "while (false);\n");
            return 0;
        }
        gf(c, "while (");
        if (econd(c, s->cond) != 0) return -1;
        gf(c, ");\n");
        return 0;
    case S_RETURN:
        indent(c, ind);
        if (s->expr) { gf(c, "return "); if (eexpr(c, s->expr) != 0) return -1; gf(c, ";\n"); }
        else         gf(c, "return;\n");
        return 0;
    case S_BREAK:    indent(c, ind); gf(c, "break;\n");    return 0;
    case S_CONTINUE: indent(c, ind); gf(c, "continue;\n"); return 0;
    case S_SWITCH: {
        /* break-terminated cases lower to an if/else chain on a single
         * evaluation of the operand; fall-through stays out of subset. */
        kfe_stmt *blk = s->thenb;
        int i, ng = 0, start[16], isdef[16], ts, ndef = 0;
        kfe_expr *vals[16];
        char tn[24];
        if (!blk || blk->kind != S_BLOCK) DECLINE("switch body not a block");
        for (i = 0; i < blk->nbody; i++) {
            kfe_stmt *t = blk->body[i];
            if (t->kind == S_CASE || t->kind == S_DEFAULT) {
                if (ng >= 16) DECLINE("too many switch cases");
                start[ng] = i; isdef[ng] = (t->kind == S_DEFAULT);
                vals[ng] = t->expr; ng++;
                if (isdef[ng - 1]) ndef++;
            } else if (ng == 0) {
                DECLINE("statement before first case label");
            }
        }
        if (ndef > 1) DECLINE("multiple default labels");
        for (i = 0; i < ng; i++) {
            int end = (i + 1 < ng) ? start[i + 1] : blk->nbody;
            if (isdef[i] && i + 1 != ng) DECLINE("default not last in switch");
            if (i + 1 < ng && (end - 1 <= start[i] ||
                (blk->body[end - 1]->kind != S_BREAK &&
                 blk->body[end - 1]->kind != S_RETURN)))
                DECLINE("switch fall-through");
        }
        if (ng == 0) { indent(c, ind); gf(c, ";\n"); return 0; }
        ts = new_tmp_sym(c, s->cond->type);
        if (ts < 0) DECLINE("symbol table full (switch)");
        if (tname(c, &s->cond->type, tn, sizeof tn) != 0) return -1;
        indent(c, ind); gf(c, "%s s%d = ", tn, ts);
        if (eexpr(c, s->cond) != 0) return -1;
        gf(c, ";\n");
        for (i = 0; i < ng; i++) {
            int end = (i + 1 < ng) ? start[i + 1] : blk->nbody;
            int j, lim = end;
            if (lim > start[i] + 1 && blk->body[lim - 1]->kind == S_BREAK)
                lim--;
            indent(c, ind);
            if (isdef[i]) {
                gf(c, "else {\n");
            } else {
                gf(c, "%sif (s%d == ", i ? "else " : "", ts);
                if (eexpr(c, vals[i]) != 0) return -1;
                gf(c, ") {\n");
            }
            for (j = start[i] + 1; j < lim; j++)
                if (estmt(c, blk->body[j], ind + 1) != 0) return -1;
            indent(c, ind); gf(c, "}\n");
        }
        return 0;
    }
    case S_CASE: case S_DEFAULT:
        DECLINE("case label outside switch");
    default:
        DECLINE("unsupported statement");
    }
}

/* ---- device-function inlining + call hoisting ---------------------------- */
/* A device call (or warp shuffle) needs statement-level emission, so before a
 * statement is emitted every such call inside its expressions is hoisted:
 * the inline/exchange code is emitted first and the call node is rewritten
 * in place to an E_VAR referencing a fresh result temp.  Children are visited
 * post-order so nested calls hoist before their parents. */

static int hoist_expr(gctx *c, kfe_expr *e);
static int inline_device(gctx *c, kfe_expr *call);
static int inline_device_void(gctx *c, kfe_expr *call);
static void expr_children(kfe_expr *e, kfe_expr **kids, int *nk);

static int expr_has_shfl(kfe_expr *e)
{
    kfe_expr *kids[KFE_MAX_ARGS + KFE_MAX_VEC + 3];
    int nk, i;
    if (!e) return 0;
    if (e->kind == E_CALL && e->is_builtin &&
        (e->builtin_id == BI_SHFL || e->builtin_id == BI_SHFL_XOR ||
         e->builtin_id == BI_SHFL_DOWN || e->builtin_id == BI_SHFL_UP))
        return 1;
    expr_children(e, kids, &nk);
    for (i = 0; i < nk; i++)
        if (expr_has_shfl(kids[i])) return 1;
    return 0;
}

static int expr_has_devcall(kfe_expr *e)
{
    kfe_expr *kids[KFE_MAX_ARGS + KFE_MAX_VEC + 3];
    int nk, i;
    if (!e) return 0;
    if (e->kind == E_CALL && !e->is_builtin && e->callee) return 1;
    expr_children(e, kids, &nk);
    for (i = 0; i < nk; i++)
        if (expr_has_devcall(kids[i])) return 1;
    return 0;
}

static void expr_children(kfe_expr *e, kfe_expr **kids, int *nk)
{
    int n = 0;
    if (!e) { *nk = 0; return; }
    if (e->a) kids[n++] = e->a;
    if (e->b) kids[n++] = e->b;
    if (e->c) kids[n++] = e->c;
    if (e->kind == E_CALL) {
        int i;
        for (i = 0; i < e->nargs; i++) if (e->args[i]) kids[n++] = e->args[i];
    }
    if (e->kind == E_COMPOUND) {
        int i;
        for (i = 0; i < e->ninit; i++) if (e->init[i]) kids[n++] = e->init[i];
    }
    *nk = n;
}

static int hoist_expr(gctx *c, kfe_expr *e)
{
    kfe_expr *kids[KFE_MAX_ARGS + KFE_MAX_VEC + 3];
    int nk, i;
    if (!e || c->declined) return c->declined ? -1 : 0;
    expr_children(e, kids, &nk);
    for (i = 0; i < nk; i++)
        if (hoist_expr(c, kids[i]) != 0) return -1;
    if (e->kind == E_CALL) {
        if (e->is_builtin) {
            switch (e->builtin_id) {
            default: return 0;
            }
        }
        if (e->callee && e->callee->is_device) {
            if (e->callee->ret.base == KFE_VOID)
                return inline_device_void(c, e);
            return inline_device(c, e);
        }
        if (e->callee) DECLINE("call to non-device function");
        if (is_alloc_name(e->name))
            DECLINE("device-side allocation not implemented (device_malloc)");
        DECLINE("unresolved function call");
    }
    return 0;
}

/* hoist all device/shuffle calls in a statement's own expressions (nested
 * statement bodies are handled when estmt reaches them) */
static int hoist_stmt(gctx *c, kfe_stmt *s)
{
    if (!s) return 0;
    switch (s->kind) {
    case S_DECL:   return hoist_expr(c, s->init);
    case S_EXPR: case S_RETURN: case S_CASE:
        return hoist_expr(c, s->expr);
    case S_IF: case S_WHILE: case S_DOWHILE: case S_SWITCH:
        return hoist_expr(c, s->cond);
    case S_FOR:
        if (s->sinit && hoist_stmt(c, s->sinit) != 0) return -1;
        /* a shuffle in the cond/inc would hoist its exchange out of the loop
         * (once instead of per-iteration): not lowerable this way */
        if (expr_has_shfl(s->scond) || expr_has_shfl(s->sinc))
            DECLINE("shuffle in for-cond/inc");
        if (expr_has_devcall(s->scond) || expr_has_devcall(s->sinc))
            DECLINE("device call in for-cond/inc");
        if (hoist_expr(c, s->scond) != 0) return -1;
        return hoist_expr(c, s->sinc);
    default: return 0;
    }
}

/* ---- AST clone with symbol remap (callee -> fresh kernel slots) ---------- */
static kfe_expr *clone_expr(kfe_expr *e, const int *map, int mapsz)
{
    kfe_expr *n;
    int i;
    if (!e) return NULL;
    n = (kfe_expr *)calloc(1, sizeof(*n));
    if (!n) return NULL;
    *n = *e;
    n->a = clone_expr(e->a, map, mapsz);
    n->b = clone_expr(e->b, map, mapsz);
    n->c = clone_expr(e->c, map, mapsz);
    for (i = 0; i < e->nargs; i++) n->args[i] = clone_expr(e->args[i], map, mapsz);
    for (i = 0; i < e->ninit; i++) n->init[i] = clone_expr(e->init[i], map, mapsz);
    if (n->kind == E_VAR && !n->is_global && n->cuda_builtin == KFE_CVAR_NONE &&
        n->sym >= 0 && n->sym < mapsz && map[n->sym] >= 0)
        n->sym = map[n->sym];
    return n;
}

static kfe_stmt *clone_stmt(kfe_stmt *s, const int *map, int mapsz)
{
    kfe_stmt *n;
    int i;
    if (!s) return NULL;
    n = (kfe_stmt *)calloc(1, sizeof(*n));
    if (!n) return NULL;
    *n = *s;
    n->init = clone_expr(s->init, map, mapsz);
    n->expr = clone_expr(s->expr, map, mapsz);
    n->cond = clone_expr(s->cond, map, mapsz);
    n->scond = clone_expr(s->scond, map, mapsz);
    n->sinc = clone_expr(s->sinc, map, mapsz);
    n->thenb = clone_stmt(s->thenb, map, mapsz);
    n->elseb = clone_stmt(s->elseb, map, mapsz);
    n->sinit = clone_stmt(s->sinit, map, mapsz);
    n->sbody = clone_stmt(s->sbody, map, mapsz);
    n->body = NULL;
    n->nbody = 0;
    if (s->kind == S_BLOCK && s->nbody > 0) {
        n->body = (kfe_stmt **)calloc((size_t)s->nbody, sizeof(kfe_stmt *));
        for (i = 0; i < s->nbody; i++) {
            n->body[i] = clone_stmt(s->body[i], map, mapsz);
            n->nbody++;
        }
    }
    if (n->kind == S_DECL && n->sym >= 0 && n->sym < mapsz && map[n->sym] >= 0)
        n->sym = map[n->sym];
    return n;
}

/* count S_RETURN nodes (inlining supports a single trailing return only) */
static int count_returns(kfe_stmt *s)
{
    int i, n;
    if (!s) return 0;
    n = (s->kind == S_RETURN) ? 1 : 0;
    for (i = 0; i < s->nbody; i++) n += count_returns(s->body[i]);
    n += count_returns(s->thenb);
    n += count_returns(s->elseb);
    n += count_returns(s->sinit);
    n += count_returns(s->sbody);
    return n;
}

/* rewrite the trailing S_RETURN into `result = expr;` (result < 0: void
 * form, bare `return;` becomes an empty statement; result == -2: early-exit
 * form, `return;` becomes `break;` out of a do { } while (false) wrapper) */
/* Early returns become breaks out of a do{...}while(0) wrapper, so the body
 * ends in a single trailing return (what the inliner requires) without moving
 * code into else arms -- that would push warp shuffles into divergent flow. */
static void ret_to_break(kfe_stmt *s, int result, kfe_type rt)
{
    int i;
    if (!s) return;
    if (s->kind == S_RETURN) {
        if (result < 0) { s->kind = S_BREAK; s->expr = NULL; return; }
        {
            kfe_expr *a = (kfe_expr *)calloc(1, sizeof(*a));
            kfe_expr *v = (kfe_expr *)calloc(1, sizeof(*v));
            kfe_stmt *as = (kfe_stmt *)calloc(1, sizeof(*as));
            kfe_stmt *bk = (kfe_stmt *)calloc(1, sizeof(*bk));
            a->kind = E_ASSIGN; a->op = OP_ASSIGN;
            v->kind = E_VAR; v->sym = result; v->type = rt;
            a->a = v; a->b = s->expr; a->type = rt;
            s->expr = NULL;
            as->kind = S_EXPR; as->expr = a;
            bk->kind = S_BREAK;
            s->kind = S_BLOCK;
            s->body = (kfe_stmt **)calloc(2, sizeof(kfe_stmt *));
            s->body[0] = as; s->body[1] = bk; s->nbody = 2;
        }
        return;
    }
    for (i = 0; i < s->nbody; i++) ret_to_break(s->body[i], result, rt);
    ret_to_break(s->thenb, result, rt);
    ret_to_break(s->elseb, result, rt);
    ret_to_break(s->sinit, result, rt);
    ret_to_break(s->sbody, result, rt);
}

static void eliminate_returns(kfe_function *f)
{
    kfe_stmt *body = f->body, *dw, *nb, *d, *r;
    kfe_expr *z, *v;
    int rs = -1, n = 0;
    if (count_returns(body) <= 1) return;
    if (!body) return;
    if (f->ret.base != KFE_VOID) {
        if (f->nsyms >= KFE_MAX_SYMS) return;
        rs = f->nsyms++;
        memset(&f->syms[rs], 0, sizeof(f->syms[rs]));
        f->syms[rs].name = strdup("__ret");
        f->syms[rs].type = f->ret;
    }
    ret_to_break(body, rs, f->ret);
    dw = (kfe_stmt *)calloc(1, sizeof(*dw));
    dw->kind = S_DOWHILE; dw->thenb = body;
    z = (kfe_expr *)calloc(1, sizeof(*z));
    z->kind = E_CONST_INT; z->li = 0;
    memset(&z->type, 0, sizeof(z->type)); z->type.base = KFE_BOOL; z->type.vec = 1;
    dw->cond = z;
    nb = (kfe_stmt *)calloc(1, sizeof(*nb));
    nb->kind = S_BLOCK;
    nb->body = (kfe_stmt **)calloc(3, sizeof(kfe_stmt *));
    if (rs >= 0) {
        d = (kfe_stmt *)calloc(1, sizeof(*d));
        d->kind = S_DECL; d->type = f->ret; d->name = strdup("__ret"); d->sym = rs;
        nb->body[n++] = d;
    }
    nb->body[n++] = dw;
    r = (kfe_stmt *)calloc(1, sizeof(*r));
    r->kind = S_RETURN;
    if (rs >= 0) {
        v = (kfe_expr *)calloc(1, sizeof(*v));
        v->kind = E_VAR; v->sym = rs; v->type = f->ret;
        r->expr = v;
    }
    nb->body[n++] = r;
    nb->nbody = n;
    f->body = nb;
}

static void ret_to_assign(kfe_stmt *s, int result)
{
    int i;
    if (!s) return;
    if (s->kind == S_RETURN) {
        kfe_expr *a, *v;
        if (result == -2) { s->kind = S_BREAK; s->expr = NULL; return; }
        if (result < 0) { s->kind = S_EXPR; s->expr = NULL; return; }
        a = (kfe_expr *)calloc(1, sizeof(*a));
        v = (kfe_expr *)calloc(1, sizeof(*v));
        a->kind = E_ASSIGN; a->op = OP_ASSIGN;
        v->kind = E_VAR; v->sym = result;
        v->type = s->expr ? s->expr->type : a->type;
        a->a = v; a->b = s->expr;
        a->type = v->type;
        s->kind = S_EXPR; s->expr = a;
        return;
    }
    for (i = 0; i < s->nbody; i++) ret_to_assign(s->body[i], result);
    ret_to_assign(s->thenb, result);
    ret_to_assign(s->elseb, result);
    ret_to_assign(s->sinit, result);
    ret_to_assign(s->sbody, result);
}

/* bind a device callee's params and emit its cloned body.  result >= 0
 * rewires the trailing return into `s<result> = expr;`; result < 0 is the
 * void statement form (bare returns stripped). */
static int inline_device_body(gctx *c, kfe_expr *call, int result)
{
    kfe_function *f = call->callee;
    int map[KFE_MAX_SYMS];
    int i;
    kfe_stmt *body;
    char tn[24];

    if (c->inline_depth >= 8) DECLINE("device inlining too deep (recursion?)");
    if (!f->body) DECLINE("device function without body");
    if (call->nargs != f->nparams) DECLINE("device call arity mismatch");

    for (i = 0; i < KFE_MAX_SYMS; i++) map[i] = -1;
    for (i = 0; i < f->nsyms && i < KFE_MAX_SYMS; i++) {
        int j, ds = -1;
        for (j = 0; j < c->ndev_shared; j++)
            if (c->dev_shared[j].fn == f && c->dev_shared[j].sym == i)
                ds = c->dev_shared[j].ksym;
        if (ds >= 0) { map[i] = ds; continue; }
        map[i] = new_tmp_sym(c, f->syms[i].type);
        c->fn->syms[map[i]].is_array = f->syms[i].is_array;
        if (map[i] < 0) DECLINE("symbol table full (inlining)");
    }

    /* param binds: scalar -> value copy; pointer -> byte offset + target;
     * &local -> direct alias of the caller's variable (output params) */
    for (i = 0; i < f->nparams; i++) {
        kfe_type pt = f->syms[i].type;
        int ns = map[i];
        if (pt.pointer) {
            kfe_expr *arg = call->args[i];
            int b, sh;
            if (arg && arg->kind == E_UNOP && arg->op == OP_ADDR &&
                arg->a && arg->a->kind == E_VAR && arg->a->sym >= 0 &&
                arg->a->sym < KFE_MAX_SYMS && !is_param(c, arg->a->sym) &&
                !arg->a->type.pointer) {
                c->sym_alias[ns] = arg->a->sym;
                c->sym_unif[ns] = c->sym_unif[arg->a->sym];
                continue;
            }
            indent(c, c->cur_ind);
            b = ptr_binding(c, arg);
            sh = ptr_shref(c, arg);
            if (b < 0 && sh < 0) {
                /* pointer to a caller local/shared array: resolve indices
                 * through sym_pinit + larr_sym (array decay) */
                if (larr_sym(c, arg) >= 0 ||
                    (arg && arg->kind == E_FIELD && arg->array_len > 0)) {
                    c->sym_binding[ns] = -1;
                    c->sym_shref[ns] = -1;
                    c->sym_pinit[ns] = arg;
                    c->sym_isnull[ns] = 0;
                    c->sym_unif[ns] = expr_unif(c, arg);
                    continue;
                }
                DECLINE("device pointer arg with unknown target");
            }
            c->sym_isnull[ns] = is_null_const(arg);
            gf(c, "uint s%d = ", ns);
            if (emit_ptr(c, arg) != 0) return -1;
            gf(c, ";\n");
            c->sym_binding[ns] = b;
            c->sym_shref[ns] = sh;
            c->sym_pinit[ns] = arg;
            c->sym_isnull[ns] = ptr_is_null(c, arg);
            gf(c, "uint bs%d = 0u;\n", ns);
            bind_record(c, ns, b);
            c->sym_unif[ns] = expr_unif(c, arg);
        } else {
            indent(c, c->cur_ind);
            if (tname(c, &pt, tn, sizeof tn) != 0) return -1;
            gf(c, "%s s%d = ", tn, ns);
            if (eexpr_as(c, &pt, call->args[i]) != 0) return -1;
            gf(c, ";\n");
            c->sym_unif[ns] = expr_unif(c, call->args[i]);
            /* keep the defining expr so ptr_align4 can follow an inlined
             * byte-offset param back to the caller's aligned expression */
            if (ns >= 0 && ns < KFE_MAX_SYMS)
                c->sym_vinit[ns] = call->args[i];
            /* struct passed by value: carry the caller's pointer-field bindings */
            if (pt.str && !pt.str->is_union && call->args[i] &&
                call->args[i]->kind == E_VAR && call->args[i]->sym >= 0 &&
                call->args[i]->sym < KFE_MAX_SYMS && ns < KFE_MAX_SYMS) {
                int q;
                for (q = 0; q < 8; q++)
                    c->fbind[ns][q] = c->fbind[call->args[i]->sym][q];
            }
        }
    }

    body = clone_stmt(f->body, map, f->nsyms);
    ret_to_assign(body, result);
    c->inline_depth++;
    {
        int ind = c->cur_ind;   /* nested estmt calls clobber cur_ind */
        if (body->kind == S_BLOCK) {
            for (i = 0; i < body->nbody; i++) {
                if (hoist_stmt(c, body->body[i]) != 0) { c->inline_depth--; return -1; }
                if (estmt(c, body->body[i], ind) != 0) { c->inline_depth--; return -1; }
            }
        } else {
            if (hoist_stmt(c, body) != 0 || estmt(c, body, ind) != 0) {
                c->inline_depth--;
                return -1;
            }
        }
    }
    c->inline_depth--;
    return 0;
}

/* inline a __device__ call: emit param binds + cloned body computing a result
 * temp, then rewrite the call node to reference that temp. */
static int inline_device(gctx *c, kfe_expr *call)
{
    kfe_function *f = call->callee;
    int result;
    int cu = expr_unif(c, call);
    char tn[24];

    if (f->ret.base == KFE_VOID) DECLINE("void device call as value");
    eliminate_returns(f);
    if (count_returns(f->body) != 1) DECLINE("device function needs single return");
    {
        kfe_stmt *last = f->body;
        if (last->kind == S_BLOCK && last->nbody > 0)
            last = last->body[last->nbody - 1];
        if (last->kind != S_RETURN) DECLINE("device return must be trailing");
    }

    result = new_tmp_sym(c, f->ret);
    if (result < 0) DECLINE("symbol table full (inlining)");
    /* declare the result temp (default-init; the trailing return assigns it) */
    indent(c, c->cur_ind);
    if (tname(c, &f->ret, tn, sizeof tn) != 0) return -1;
    if (f->ret.str && !f->ret.str->is_union) {
        int has_arr = 0, q;
        for (q = 0; q < f->ret.str->nfields; q++)
            if (f->ret.str->fields[q].array_len > 0) has_arr = 1;
        if (has_arr) { gf(c, "%s s%d;\n", tn, result); goto result_decl_done; }
    }
    gf(c, "%s s%d = ", tn, result);
    if (f->ret.vec > 1) {
        /* vecN result: zero all components */
        int k;
        gf(c, "%s(", tn);
        for (k = 0; k < f->ret.vec; k++) {
            if (k) gf(c, ", ");
            gf(c, is_float_t(f->ret) ? "0.0" : "0");
        }
        gf(c, ")");
    } else if (f->ret.str && !f->ret.str->is_union) {
        int k;
        gf(c, "%s(", tn);
        for (k = 0; k < f->ret.str->nfields; k++) {
            kfe_type ft = f->ret.str->fields[k].type;
            if (k) gf(c, ", ");
            if (f->ret.str->fields[k].array_len > 0) gf(c, "0u");
            else if (ft.pointer) gf(c, "0u");
            else if (is_float_t(ft)) gf(c, "0.0");
            else gf(c, base_vkind(ft.base) == VK_UINT ? "0u" : "0");
        }
        gf(c, ")");
    } else if (is_float_t(f->ret)) {
        gf(c, "0.0");
    } else {
        gf(c, base_vkind(f->ret.base) == VK_UINT ? "0u" : "0");
    }
    gf(c, ";\n");
result_decl_done:

    if (inline_device_body(c, call, result) != 0) return -1;

    /* rewrite the call site to the result temp */
    call->kind = E_VAR;
    call->sym = result;
    call->type = f->ret;
    call->is_builtin = 0;
    call->callee = NULL;
    call->cuda_builtin = KFE_CVAR_NONE;
    call->is_global = 0;
    c->sym_unif[result] = cu;
    return 0;
}

/* any return other than a single trailing one is an early exit */
static int has_early_return(kfe_stmt *body)
{
    kfe_stmt *last;
    if (!body) return 0;
    if (count_returns(body) == 0) return 0;
    last = body;
    if (last->kind == S_BLOCK && last->nbody > 0)
        last = last->body[last->nbody - 1];
    if (last->kind == S_RETURN && count_returns(body) == 1) return 0;
    return 1;
}

/* a return nested in a loop/switch cannot lower to `break;` (it would bind
 * to the inner construct instead of the inlining wrapper) */
static int return_in_loop(kfe_stmt *s, int inloop)
{
    int i;
    if (!s) return 0;
    if (s->kind == S_RETURN) return inloop;
    if (s->kind == S_FOR || s->kind == S_WHILE ||
        s->kind == S_DOWHILE || s->kind == S_SWITCH)
        inloop = 1;
    for (i = 0; i < s->nbody; i++)
        if (return_in_loop(s->body[i], inloop)) return 1;
    return return_in_loop(s->thenb, inloop) ||
           return_in_loop(s->elseb, inloop) ||
           return_in_loop(s->sinit, inloop) ||
           return_in_loop(s->sbody, inloop);
}

/* every S_RETURN in a void callee must be a bare `return;` */
static int returns_bare(kfe_stmt *s)
{
    int i;
    if (!s) return 1;
    if (s->kind == S_RETURN && s->expr) return 0;
    for (i = 0; i < s->nbody; i++)
        if (!returns_bare(s->body[i])) return 0;
    return returns_bare(s->thenb) && returns_bare(s->elseb) &&
           returns_bare(s->sinit) && returns_bare(s->sbody);
}

/* inline a void __device__ call in statement position: binds + body, then
 * the call node becomes a harmless constant (the statement emits `0;`). */
static int inline_device_void(gctx *c, kfe_expr *call)
{
    kfe_function *f = call->callee;
    int early;
    if (!returns_bare(f->body))
        DECLINE("void device function returns a value");
    early = has_early_return(f->body);
    if (early && return_in_loop(f->body, 0))
        DECLINE("early return inside loop in void device function");
    if (early) {
        /* do { body } while (false): each early `return;` becomes `break;` */
        indent(c, c->cur_ind);
        gf(c, "do {\n");
        c->cur_ind++;
        if (inline_device_body(c, call, -2) != 0) { c->cur_ind--; return -1; }
        c->cur_ind--;
        indent(c, c->cur_ind);
        gf(c, "} while (false);\n");
    } else {
        if (inline_device_body(c, call, -1) != 0) return -1;
    }
    call->kind = E_CONST_INT;
    call->li = 0; call->ld = 0.0;
    memset(&call->type, 0, sizeof call->type);
    call->type.base = KFE_INT; call->type.vec = 1;
    call->is_builtin = 0;
    call->callee = NULL;
    call->cuda_builtin = KFE_CVAR_NONE;
    call->is_global = 0;
    return 0;
}

/* ---- warp-uniform if-conversion ------------------------------------------ */
/* A warp-uniform if (e.g. `if (wid == 0)`) containing a shuffle cannot guard
 * the emulated exchange: its barriers must be reached by the whole work
 * group.  Convert it instead: the condition becomes a bool predicate, the
 * shuffle exchanges stay unconditional (hoisted by hoist_stmt), and every
 * side effect is guarded by the predicate.  Inactive warps exchange garbage
 * into their own shfl slots, which no active lane reads. */

/* scan for warp shuffles (flags&1) / work-group barriers (flags&2) /
 * warp barriers (flags&4), descending into __device__ callees (they will be
 * inlined into this flow) */
static int expr_flow_flags(kfe_program *p, kfe_expr *e, int depth, int flags)
{
    kfe_expr *kids[KFE_MAX_ARGS + KFE_MAX_VEC + 3];
    int nk, i;
    if (!e) return 0;
    if (e->kind == E_CALL) {
        if (e->is_builtin) {
            if ((flags & 1) && (e->builtin_id == BI_SHFL ||
                e->builtin_id == BI_SHFL_XOR || e->builtin_id == BI_SHFL_DOWN ||
                e->builtin_id == BI_SHFL_UP))
                return 1;
            if ((flags & 2) && e->builtin_id == BI_BARRIER) return 1;
            if ((flags & 4) && e->builtin_id == BI_SYNCWARP) return 1;
        } else if (e->callee && e->callee->is_device && e->callee->body &&
                   depth < 8) {
            if (stmt_flow_flags(p, e->callee->body, depth + 1, flags)) return 1;
        }
    }
    expr_children(e, kids, &nk);
    for (i = 0; i < nk; i++)
        if (expr_flow_flags(p, kids[i], depth, flags)) return 1;
    return 0;
}

static int stmt_flow_flags(kfe_program *p, kfe_stmt *s, int depth, int flags)
{
    int i;
    if (!s) return 0;
    if (expr_flow_flags(p, s->init, depth, flags) ||
        expr_flow_flags(p, s->expr, depth, flags) ||
        expr_flow_flags(p, s->cond, depth, flags) ||
        expr_flow_flags(p, s->scond, depth, flags) ||
        expr_flow_flags(p, s->sinc, depth, flags))
        return 1;
    for (i = 0; i < s->nbody; i++)
        if (stmt_flow_flags(p, s->body[i], depth, flags)) return 1;
    return stmt_flow_flags(p, s->thenb, depth, flags) ||
           stmt_flow_flags(p, s->elseb, depth, flags) ||
           stmt_flow_flags(p, s->sinit, depth, flags) ||
           stmt_flow_flags(p, s->sbody, depth, flags);
}

/* thread-divergence taint: could this expression's value differ across lanes?
 * Conservative: threadIdx, memory reads (shared/global), shuffles and
 * unresolved calls taint; pure arithmetic on params, constants and uniform
 * builtins (blockIdx/blockDim/gridDim) does not.  Locals are covered through
 * their declaration initialisers and assignments in the statement walk. */
static int expr_div_taint(kfe_program *p, kfe_expr *e, int depth)
{
    kfe_expr *kids[KFE_MAX_ARGS + KFE_MAX_VEC + 3];
    int nk, i;
    if (!e) return 0;
    switch (e->kind) {
    case E_VAR:
        if (e->cuda_builtin == KFE_CVAR_THREAD_IDX) return 1;
        if (e->cuda_builtin != KFE_CVAR_NONE) return 0;
        if (e->is_global) return 1;
        return 0;
    case E_INDEX: case E_FIELD:
        return 1;
    case E_CALL:
        if (e->is_builtin) {
            if (e->builtin_id == BI_SHFL || e->builtin_id == BI_SHFL_XOR ||
                e->builtin_id == BI_SHFL_DOWN || e->builtin_id == BI_SHFL_UP)
                return 1;
        } else if (e->callee && e->callee->is_device && e->callee->body &&
                   depth < 8) {
            if (stmt_div_taint(p, e->callee->body, depth + 1)) return 1;
        } else {
            return 1;
        }
        break;
    default: break;
    }
    expr_children(e, kids, &nk);
    for (i = 0; i < nk; i++)
        if (expr_div_taint(p, kids[i], depth)) return 1;
    return 0;
}

static int stmt_div_taint(kfe_program *p, kfe_stmt *s, int depth)
{
    int i;
    if (!s) return 0;
    if (expr_div_taint(p, s->init, depth) ||
        expr_div_taint(p, s->expr, depth) ||
        expr_div_taint(p, s->cond, depth) ||
        expr_div_taint(p, s->scond, depth) ||
        expr_div_taint(p, s->sinc, depth))
        return 1;
    for (i = 0; i < s->nbody; i++)
        if (stmt_div_taint(p, s->body[i], depth)) return 1;
    return stmt_div_taint(p, s->thenb, depth) ||
           stmt_div_taint(p, s->elseb, depth) ||
           stmt_div_taint(p, s->sinit, depth) ||
           stmt_div_taint(p, s->sbody, depth);
}


static int stmt_has_jump(kfe_stmt *s)
{
    int i;
    if (!s) return 0;
    if (s->kind == S_RETURN || s->kind == S_BREAK || s->kind == S_CONTINUE)
        return 1;
    for (i = 0; i < s->nbody; i++) if (stmt_has_jump(s->body[i])) return 1;
    return stmt_has_jump(s->thenb) || stmt_has_jump(s->elseb) ||
           stmt_has_jump(s->sinit) || stmt_has_jump(s->sbody);
}

/* emit then/else bodies flat under predicate ps: declarations stay visible
 * to following statements, pred_stmt guards each effect */
static int ifconv_emit(gctx *c, kfe_stmt *thenb, kfe_stmt *elseb, int ps, int ind)
{
    int save = c->pred_sym, i, rc = 0;
    kfe_type bt;
    memset(&bt, 0, sizeof bt); bt.base = KFE_BOOL; bt.vec = 1;
    c->pred_sym = ps;
    if (thenb) {
        if (thenb->kind == S_BLOCK) {
            for (i = 0; i < thenb->nbody; i++)
                if (estmt(c, thenb->body[i], ind) != 0) { rc = -1; break; }
        } else if (estmt(c, thenb, ind) != 0) rc = -1;
    }
    if (rc == 0 && elseb) {
        int ns = new_tmp_sym(c, bt);
        if (ns < 0) { c->pred_sym = save; DECLINE("symbol table full (if-conversion)"); }
        c->sym_unif[ns] = c->sym_unif[ps];
        indent(c, ind); gf(c, "bool s%d = !s%d;\n", ns, ps);
        c->pred_sym = ns;
        if (elseb->kind == S_BLOCK) {
            for (i = 0; i < elseb->nbody; i++)
                if (estmt(c, elseb->body[i], ind) != 0) { rc = -1; break; }
        } else if (estmt(c, elseb, ind) != 0) rc = -1;
    }
    c->pred_sym = save;
    return rc;
}

static int estmt_ifconv(gctx *c, kfe_stmt *s, int ind)
{
    kfe_type bt;
    int ps;
    if (stmt_has_jump(s->thenb) || stmt_has_jump(s->elseb))
        DECLINE("jump in if-converted flow");
    if (stmt_flow_flags(c->prog, s->thenb, 0, 2) ||
        stmt_flow_flags(c->prog, s->elseb, 0, 2))
        DECLINE("barrier in if-converted flow");
    memset(&bt, 0, sizeof bt); bt.base = KFE_BOOL; bt.vec = 1;
    ps = new_tmp_sym(c, bt);
    if (ps < 0) DECLINE("symbol table full (if-conversion)");
    c->sym_unif[ps] = UNIF_WARP;
    indent(c, ind); gf(c, "bool s%d = ", ps);
    if (econd(c, s->cond) != 0) return -1;
    gf(c, ";\n");
    return ifconv_emit(c, s->thenb, s->elseb, ps, ind);
}

/* emit one statement inside an if-converted region.  Shuffle exchanges were
 * already hoisted unconditionally by hoist_stmt; declarations are emitted
 * with a default init so the name stays visible, and the effect (initializer
 * assignment, store, ...) is guarded by the predicate. */
static int pred_stmt(gctx *c, kfe_stmt *s, int ind, int *handled)
{
    int ps = c->pred_sym, save, rc;
    *handled = 1;
    switch (s->kind) {
    case S_DECL: {
        kfe_expr *asg, *v;
        char tn[24];
        if (s->type.as == KFE_AS_LOCAL && s->is_array) return 0; /* prologue */
        if (s->type.str && s->type.str->is_union) {
            if (s->init) DECLINE("union init in predicated flow");
            indent(c, ind); gf(c, "uint s%d = 0u;\n", s->sym);
            return 0;
        }
        if (s->is_array) {
            if (s->init) DECLINE("local array initializer in predicated flow");
            if (tname(c, &s->type, tn, sizeof tn) != 0) return -1;
            indent(c, ind);
            gf(c, "%s s%d[%d];\n", tn, s->sym, s->array_len);
            return 0;
        }
        indent(c, ind);
        if (s->type.pointer) {
            gf(c, "uint s%d = 0u;\n", s->sym);
            if (s->init && s->sym >= 0 && s->sym < KFE_MAX_SYMS) {
                c->sym_binding[s->sym] = ptr_binding(c, s->init);
                c->sym_shref[s->sym] = ptr_shref(c, s->init);
                c->sym_pinit[s->sym] = s->init;
                c->sym_isnull[s->sym] = ptr_is_null(c, s->init);
            }
        } else {
            if (tname(c, &s->type, tn, sizeof tn) != 0) return -1;
            gf(c, "%s s%d = ", tn, s->sym);
            if (s->type.vec > 1) {
                int k;
                gf(c, "%s(", tn);
                for (k = 0; k < s->type.vec; k++) {
                    if (k) gf(c, ", ");
                    gf(c, is_float_t(s->type) ? "0.0" : "0");
                }
                gf(c, ");\n");
            } else if (s->type.base == KFE_BOOL) {
                gf(c, "false;\n");
            } else if (is_float_t(s->type)) {
                gf(c, "0.0;\n");
            } else {
                gf(c, base_vkind(s->type.base) == VK_UINT ? "0u;\n" : "0;\n");
            }
        }
        record_decl_unif(c, s);
        if (!s->init) return 0;
        /* predicated initializer assignment */
        asg = (kfe_expr *)calloc(1, sizeof(*asg));
        v = (kfe_expr *)calloc(1, sizeof(*v));
        if (!asg || !v) DECLINE("out of memory (predicated decl)");
        v->kind = E_VAR; v->sym = s->sym; v->type = s->type;
        asg->kind = E_ASSIGN; asg->op = OP_ASSIGN;
        asg->a = v; asg->b = s->init; asg->type = s->type;
        indent(c, ind); gf(c, "if (s%d)\n", ps); indent(c, ind); gf(c, "{\n");
        save = c->pred_sym; c->pred_sym = -1;
        rc = eassign_stmt(c, asg, ind + 1);
        c->pred_sym = save;
        indent(c, ind); gf(c, "}\n");
        free(v); free(asg);
        return rc;
    }
    case S_EXPR:
        indent(c, ind); gf(c, "if (s%d)\n", ps); indent(c, ind); gf(c, "{\n");
        save = c->pred_sym; c->pred_sym = -1;
        rc = estmt(c, s, ind + 1);
        c->pred_sym = save;
        indent(c, ind); gf(c, "}\n");
        return rc;
    case S_IF: {
        int ul = expr_unif(c, s->cond);
        int shfl = stmt_flow_flags(c->prog, s->thenb, 0, 1) ||
                   stmt_flow_flags(c->prog, s->elseb, 0, 1);
        if (stmt_flow_flags(c->prog, s->thenb, 0, 2) ||
            stmt_flow_flags(c->prog, s->elseb, 0, 2))
            DECLINE("barrier in predicated flow");
        if (stmt_flow_flags(c->prog, s->thenb, 0, 4) ||
            stmt_flow_flags(c->prog, s->elseb, 0, 4))
            DECLINE("syncwarp in predicated flow (warp_sync)");
        if (!shfl) {
            /* no exchange inside: guard the whole if (else included) */
            indent(c, ind); gf(c, "if (s%d)\n", ps); indent(c, ind); gf(c, "{\n");
            save = c->pred_sym; c->pred_sym = -1;
            rc = estmt(c, s, ind + 1);
            c->pred_sym = save;
            indent(c, ind); gf(c, "}\n");
            return rc;
        }
        if (ul == UNIF_DIV) {
            if (!div_shfl_ok()) DECLINE("shuffle in divergent flow");
            c->div_shfl = 1;
        }
        /* nested convertible if: combine the predicates */
        {
            kfe_type bt;
            int qs;
            memset(&bt, 0, sizeof bt); bt.base = KFE_BOOL; bt.vec = 1;
            qs = new_tmp_sym(c, bt);
            if (qs < 0) DECLINE("symbol table full (if-conversion)");
            c->sym_unif[qs] = ul < c->sym_unif[ps] ? ul : c->sym_unif[ps];
            indent(c, ind); gf(c, "bool s%d = s%d && ", qs, ps);
            if (econd(c, s->cond) != 0) return -1;
            gf(c, ";\n");
            if (stmt_has_jump(s->thenb) || stmt_has_jump(s->elseb))
                DECLINE("jump in if-converted flow");
            return ifconv_emit(c, s->thenb, s->elseb, qs, ind);
        }
    }
    case S_FOR: case S_WHILE: case S_DOWHILE: {
        int shfl = stmt_flow_flags(c->prog, s->sbody, 0, 1) ||
                   stmt_flow_flags(c->prog, s->thenb, 0, 1);
        if (stmt_flow_flags(c->prog, s->sbody, 0, 2) ||
            stmt_flow_flags(c->prog, s->thenb, 0, 2))
            DECLINE("barrier in predicated flow");
        if (!shfl) {
            indent(c, ind); gf(c, "if (s%d)\n", ps); indent(c, ind); gf(c, "{\n");
            save = c->pred_sym; c->pred_sym = -1;
            rc = estmt(c, s, ind + 1);
            c->pred_sym = save;
            indent(c, ind); gf(c, "}\n");
            return rc;
        }
        if (s->kind == S_DOWHILE) DECLINE("shuffle in predicated do-while");
        /* the exchange runs every iteration on every lane, so the loop
         * control must be warp-uniform; only the body effects are guarded */
        if (s->kind == S_FOR) {
            if (s->sinit && s->sinit->kind == S_DECL)
                record_decl_unif(c, s->sinit);   /* loop var visible to cond */
            if (s->sinit) {
                kfe_expr *ie = s->sinit->kind == S_DECL ? s->sinit->init :
                               s->sinit->expr;
                if (expr_unif(c, ie) < UNIF_WARP)
                    DECLINE("divergent loop in if-converted flow");
            }
            if (expr_unif(c, s->scond) < UNIF_WARP ||
                expr_unif(c, s->sinc) < UNIF_WARP)
                DECLINE("divergent loop in if-converted flow");
            save = c->pred_sym; c->pred_sym = -1;
            rc = efor_hdr(c, s, ind);
            c->pred_sym = save;
            if (rc != 0) return -1;
            return ebody(c, s->sbody, ind);
        }
        if (expr_unif(c, s->cond) < UNIF_WARP)
            DECLINE("divergent loop in if-converted flow");
        indent(c, ind); gf(c, "while (");
        save = c->pred_sym; c->pred_sym = -1;
        rc = econd(c, s->cond);
        c->pred_sym = save;
        if (rc != 0) return -1;
        gf(c, ")\n");
        return ebody(c, s->thenb, ind);
    }
    case S_RETURN: case S_BREAK: case S_CONTINUE:
        DECLINE("jump in if-converted flow");
    default:
        *handled = 0;   /* S_BLOCK etc: fall through with predicate active */
        return 0;
    }
}

/* ---- shared-array pre-pass ----------------------------------------------- */
static void collect_shared_expr(gctx *c, kfe_expr *e, int depth);

/* register a callee's __shared__ arrays under fresh kernel symbols (once per
 * (callee, symbol); sequential inlined call sites reuse the same storage) */
static void collect_shared_fn_stmt(gctx *c, kfe_function *f, kfe_stmt *s,
                                   int depth)
{
    int i, j;
    if (!s || depth > 8) return;
    if (s->kind == S_DECL && s->type.as == KFE_AS_LOCAL && s->is_array) {
        int found = 0;
        for (j = 0; j < c->ndev_shared; j++)
            if (c->dev_shared[j].fn == f && c->dev_shared[j].sym == s->sym)
                found = 1;
        if (!found && c->ndev_shared < 64 && c->nshared < MAX_SHARED) {
            int ks = new_tmp_sym(c, s->type);
            if (ks >= 0) {
                c->fn->syms[ks].is_array = 1;
                c->fn->syms[ks].array_dim1 = f->syms[s->sym].array_dim1;
                j = c->ndev_shared++;
                c->dev_shared[j].fn = f;
                c->dev_shared[j].sym = s->sym;
                c->dev_shared[j].ksym = ks;
                c->shared_sym[c->nshared] = ks;
                c->shared_len[c->nshared] = s->array_len;
                c->shared_type[c->nshared] = s->type;
                c->nshared++;
            }
        }
    }
    collect_shared_expr(c, s->init, depth);
    collect_shared_expr(c, s->expr, depth);
    collect_shared_expr(c, s->cond, depth);
    collect_shared_expr(c, s->scond, depth);
    collect_shared_expr(c, s->sinc, depth);
    for (i = 0; i < s->nbody; i++)
        collect_shared_fn_stmt(c, f, s->body[i], depth);
    collect_shared_fn_stmt(c, f, s->thenb, depth);
    collect_shared_fn_stmt(c, f, s->elseb, depth);
    collect_shared_fn_stmt(c, f, s->sinit, depth);
    collect_shared_fn_stmt(c, f, s->sbody, depth);
}

static void collect_shared_fn(gctx *c, kfe_function *f, int depth)
{
    collect_shared_fn_stmt(c, f, f->body, depth);
}

static void collect_shared_expr(gctx *c, kfe_expr *e, int depth)
{
    kfe_expr *kids[KFE_MAX_ARGS + KFE_MAX_VEC + 3];
    int nk, i;
    if (!e || depth > 8) return;
    if (e->kind == E_CALL && !e->is_builtin && e->callee &&
        e->callee->is_device && e->callee->body)
        collect_shared_fn(c, e->callee, depth + 1);
    expr_children(e, kids, &nk);
    for (i = 0; i < nk; i++) collect_shared_expr(c, kids[i], depth);
}

static void collect_shared(gctx *c, kfe_stmt *s)
{
    int i;
    if (!s) return;
    if (s->kind == S_DECL && s->type.as == KFE_AS_LOCAL && s->is_array &&
        c->nshared < MAX_SHARED) {
        c->shared_sym[c->nshared] = s->sym;
        c->shared_len[c->nshared] = s->array_len;
        c->shared_type[c->nshared] = s->type;
        c->nshared++;
    }
    collect_shared_expr(c, s->init, 0);
    collect_shared_expr(c, s->expr, 0);
    collect_shared_expr(c, s->cond, 0);
    collect_shared_expr(c, s->scond, 0);
    collect_shared_expr(c, s->sinc, 0);
    for (i = 0; i < s->nbody; i++) collect_shared(c, s->body[i]);
    collect_shared(c, s->thenb);
    collect_shared(c, s->elseb);
    collect_shared(c, s->sinit);
    collect_shared(c, s->sbody);
}

/* does any reachable code use a warp shuffle?  (prologue must declare the
 * shared exchange scratch before main, so scan ahead of emission) */
static int stmt_has_shfl(kfe_stmt *s)
{
    int i;
    if (!s) return 0;
    if (expr_has_shfl(s->init) || expr_has_shfl(s->expr) ||
        expr_has_shfl(s->cond) || expr_has_shfl(s->scond) ||
        expr_has_shfl(s->sinc))
        return 1;
    for (i = 0; i < s->nbody; i++) if (stmt_has_shfl(s->body[i])) return 1;
    return stmt_has_shfl(s->thenb) || stmt_has_shfl(s->elseb) ||
           stmt_has_shfl(s->sinit) || stmt_has_shfl(s->sbody);
}

/* Reachability scan: only device functions actually called (transitively)
 * from this kernel count.  ops_all.cu links every operator into one TU, so
 * a TU-wide scan would flag vec_add because an unrelated q4k helper
 * shuffles.  The seen-list keeps recursive call chains linear. */
struct shfl_ctx {
    kfe_function **seen;
    int nseen;
};

static int stmt_uses_shfl(kfe_stmt *s, struct shfl_ctx *c);

static int fn_uses_shfl(kfe_function *f, struct shfl_ctx *c)
{
    int i;
    for (i = 0; i < c->nseen; i++)
        if (c->seen[i] == f) return 0;
    c->seen[c->nseen++] = f;
    return stmt_uses_shfl(f->body, c);
}

static int expr_uses_shfl(kfe_expr *e, struct shfl_ctx *c)
{
    kfe_expr *kids[KFE_MAX_ARGS + KFE_MAX_VEC + 3];
    int nk, i;
    if (!e) return 0;
    if (e->kind == E_CALL && e->is_builtin &&
        (e->builtin_id == BI_SHFL || e->builtin_id == BI_SHFL_XOR ||
         e->builtin_id == BI_SHFL_DOWN || e->builtin_id == BI_SHFL_UP))
        return 1;
    if (e->kind == E_CALL && !e->is_builtin && e->callee &&
        e->callee->is_device && e->callee->body &&
        fn_uses_shfl(e->callee, c))
        return 1;
    expr_children(e, kids, &nk);
    for (i = 0; i < nk; i++)
        if (expr_uses_shfl(kids[i], c)) return 1;
    return 0;
}

static int stmt_uses_shfl(kfe_stmt *s, struct shfl_ctx *c)
{
    int i;
    if (!s) return 0;
    if (expr_uses_shfl(s->init, c) || expr_uses_shfl(s->expr, c) ||
        expr_uses_shfl(s->cond, c) || expr_uses_shfl(s->scond, c) ||
        expr_uses_shfl(s->sinc, c))
        return 1;
    for (i = 0; i < s->nbody; i++)
        if (stmt_uses_shfl(s->body[i], c)) return 1;
    return stmt_uses_shfl(s->thenb, c) || stmt_uses_shfl(s->elseb, c) ||
           stmt_uses_shfl(s->sinit, c) || stmt_uses_shfl(s->sbody, c);
}

static int prog_uses_shfl(kfe_program *p, kfe_stmt *body, int depth)
{
    struct shfl_ctx c;
    int i, r;
    (void)depth;
    c.seen = (kfe_function **)calloc((size_t)p->nfuncs + 1, sizeof *c.seen);
    c.nseen = 0;
    if (!c.seen) {
        /* no scratch: fall back to the conservative TU-wide answer */
        if (stmt_has_shfl(body)) return 1;
        for (i = 0; i < p->nfuncs; i++)
            if (p->funcs[i]->is_device && p->funcs[i]->body &&
                stmt_has_shfl(p->funcs[i]->body))
                return 1;
        return 0;
    }
    r = stmt_uses_shfl(body, &c);
    free(c.seen);
    return r;
}

/* ---- parameter classification -------------------------------------------- */
static int classify_params(gctx *c)
{
    kfe_function *fn = c->fn;
    struct kmeta_kernel *m = c->meta;
    int i, binding = 0;
    unsigned param_offset = 0;

    memset(m, 0, sizeof(*m));
    snprintf(m->name, sizeof m->name, "%s", fn->name);
    m->nparams = fn->nparams;
    m->rows_per_group = (uint16_t)fn->rows_per_group;
    m->grid_stride = (uint16_t)fn->grid_stride;

    for (i = 0; i < fn->nparams && i < (int)KMETA_MAX_PARAMS; i++) {
        kfe_type t = fn->syms[i].type;
        struct kmeta_param *a = &m->params[i];
        unsigned size;
        a->ordinal = (uint16_t)i;
        a->uniform_dword = 0xffff;
        if (i < KFE_MAX_SYMS) c->sym_unif[i] = UNIF_WG;   /* uniforms/base 0 */
        if (t.pointer) {
            if (t.as == KFE_AS_LOCAL) DECLINE("__shared__ kernel argument");
            if (binding >= (int)KMETA_MAX_SSBO) {
                char msg[64];
                snprintf(msg, sizeof msg, "too many buffer args (>%u)",
                         KMETA_MAX_SSBO);
                DECLINE(msg);
            }
            size = 8;
            a->kind = KMETA_ARG_POINTER;
            a->binding = (uint16_t)binding;
            if (t.is_const) a->flags |= KMETA_PARAM_READONLY;
            {
                kfe_type pt = t; pt.pointer = 0;
                a->elem_size = (uint16_t)type_bytes(&pt);
                a->elem_base = (uint16_t)elem_kind(pt.base, pt.vec);
            }
            c->ssbo_elem[binding] = a->elem_base;
            m->pointer_ordinals[binding] = (uint16_t)i;
            if (i < KFE_MAX_SYMS) c->sym_binding[i] = binding;
            binding++;
        } else if (t.vec == 1) {
            size = 4;
            a->kind = KMETA_ARG_SCALAR;
            a->binding = 0xffff;
            a->elem_base = (uint16_t)elem_kind(t.base, 1);
            m->scalar_count++;
            /* "// q8b_rows_per_group N <param> [<param>...]": these arguments
             * are the row counts the launcher sizes the dispatch grid from
             * (a fused multi-weight kernel lists every row count; the launch
             * sums one workgroup per rows_per_group rows over all of them) */
            if (fn->rows_per_group && fn->rows_param[0] && fn->syms[i].name) {
                const char *rp = fn->rows_param;
                size_t nl = strlen(fn->syms[i].name);
                while (*rp) {
                    const char *sp = strchr(rp, ' ');
                    size_t tl = sp ? (size_t)(sp - rp) : strlen(rp);
                    if (tl == nl && strncmp(rp, fn->syms[i].name, nl) == 0) {
                        a->flags |= KMETA_PARAM_ROWS;
                        break;
                    }
                    if (!sp) break;
                    rp = sp + 1;
                }
            }
        } else {
            DECLINE("vector/struct by-value kernel argument");
        }
        a->size = (uint16_t)size;
        param_offset = (param_offset + size - 1) & ~(size - 1);
        a->offset = (uint16_t)param_offset;
        param_offset += size;
    }
    m->pointer_count = (uint16_t)binding;
    /* local_size: __launch_bounds__ reqd_wg or default */
    if (fn->has_reqd_wg && fn->reqd_wg[0] > 0) {
        c->local_size[0] = fn->reqd_wg[0];
        c->local_size[1] = fn->reqd_wg[1] > 0 ? fn->reqd_wg[1] : 1;
        c->local_size[2] = fn->reqd_wg[2] > 0 ? fn->reqd_wg[2] : 1;
    } else {
        c->local_size[0] = LOCAL_SIZE_DEFAULT_X;
        c->local_size[1] = 1;
        c->local_size[2] = 1;
    }
    m->local_size[0] = c->local_size[0];
    m->local_size[1] = c->local_size[1];
    m->local_size[2] = c->local_size[2];
    return c->declined ? -1 : 0;
}

/* ---- entry point --------------------------------------------------------- */
char *kudacc_glsl_kernel(kfe_program *prog, kfe_function *kernel,
                         struct kmeta_kernel *meta, char *err, size_t errsz,
                         unsigned profile)
{
    gctx c;
    int i;

    if (err && errsz) err[0] = '\0';
    if (!kernel || !meta) return NULL;
    s_fp64 = s_fp64_target;
    memset(&c, 0, sizeof(c));
    /* These recursion guards are file-scope, so a decline that unwinds through
     * an early return can leave them elevated and poison every later kernel
     * in the TU.  They are per-kernel state: start each kernel at zero. */
    pb_depth = ps_depth = larr_depth = pn_depth = pnull_depth = cs_depth = 0;
    for (i = 0; i < KFE_MAX_SYMS; i++) {
        c.sym_binding[i] = -1; c.sym_shref[i] = -1; c.sym_alias[i] = -1;
        c.sym_pinit[i] = NULL;
        c.sym_nbl[i] = 0; c.sym_bsel[i] = -1;
        { int q; for (q = 0; q < 8; q++) c.fbind[i][q] = -1; }
    }
    c.pred_sym = -1;
    c.prog = prog; c.fn = kernel; c.meta = meta;

    if (!kernel->is_kernel) { decl(&c, "not a kernel"); goto fail; }
    if (classify_params(&c) != 0) goto fail;
    collect_shared(&c, kernel->body);
    c.uses_shuffle = prog_uses_shfl(prog, kernel->body, 0);
    c.shfl_scratch = 0;   /* hardware subgroup shuffle: no shared scratch */

    /* shared bytes */
    {
        uint32_t sh = 0;
        for (i = 0; i < c.nshared; i++) {
            kfe_type et = c.shared_type[i]; et.pointer = 0;
            sh += glsl_shared_bytes(&et) * c.shared_len[i];
        }
        if (c.shfl_scratch) sh += (uint32_t)(4 * SHFL_SCRATCH_MAX);
        meta->shared_size = sh;
    }

    /* --- prologue --- */
    if (profile == KMETA_GLSL_DESK450)      gf(&c, "#version 450\n");
    else if (profile == KMETA_GLSL_ES320)   gf(&c, "#version 320 es\n");
    else                                    gf(&c, "#version 310 es\n");
    gf(&c, "#extension GL_KHR_shader_subgroup_shuffle : require\n");
    gf(&c, "#extension GL_KHR_shader_subgroup_shuffle_relative : require\n");
    gf(&c, "#extension GL_KHR_shader_subgroup_basic : require\n");
    gf(&c, "precision highp float;\n");
    gf(&c, "precision highp int;\n\n");
    /* GLSL signed % can lower to umod; keep C remainder and evaluate operands once. */
    gf(&c, "int kfe_srem(int x, int y) { return x - (x / y) * y; }\n\n");
    gf(&c, "layout(local_size_x = %d, local_size_y = %d, local_size_z = %d) in;\n\n",
       c.local_size[0], c.local_size[1], c.local_size[2]);

    for (i = 0; i < meta->pointer_count; i++) {
        int ord = meta->pointer_ordinals[i];
        gf(&c, "layout(std430, binding = %d) %sbuffer Buf%d { %s b%d[]; };\n",
           i, (meta->params[ord].flags & KMETA_PARAM_READONLY) ? "readonly " : "",
           i, ssbo_elem_name(c.ssbo_elem[i]), i);
    }
    gf(&c, "\n");

    for (i = 0; i < meta->nparams; i++) {
        char tn[24];
        if (meta->params[i].kind != KMETA_ARG_SCALAR) continue;
        if (tname(&c, &kernel->syms[i].type, tn, sizeof tn) != 0) goto fail;
        gf(&c, "uniform %s p%d;\n", tn, i);
    }
    gf(&c, "uniform uint u_gdimx;\nuniform uint u_gdimy;\nuniform uint u_gdimz;\n"
           "uniform uint u_bdimx;\nuniform uint u_bdimy;\nuniform uint u_bdimz;\n"
           "uniform uint u_null_mask;\n\n");

    /* shared globals */
    for (i = 0; i < c.nshared; i++) {
        char tn[24];
        kfe_type et = c.shared_type[i]; et.pointer = 0; et.as = KFE_AS_PRIVATE;
        if (tname(&c, &et, tn, sizeof tn) != 0) goto fail;
        gf(&c, "shared %s sh%d[%d];\n", tn, c.shared_sym[i], c.shared_len[i]);
    }
    if (c.nshared) gf(&c, "\n");
    if (c.shfl_scratch)
        gf(&c, "shared float shfl[%d];\n\n", SHFL_SCRATCH_MAX);

    /* --- main() --- */
    /* PTX prmt.b32 generic form: nibble bits 2:0 pick one of 8 source bytes
     * (a=0..3, b=4..7); bit 3 replicates the selected byte's MSB. */
    /* GLSL struct definitions for aggregates used by value (pointer fields
     * become uint byte offsets, matching the pointer model). */
    {
        int si, fi;
        for (si = 0; si < prog->nstructs; si++) {
            kfe_struct *st = prog->structs[si];
            if (!st || st->is_union || !st->name) continue;
            gf(&c, "struct S%s {\n", st->name);
            for (fi = 0; fi < st->nfields; fi++) {
                char ftn[24];
                kfe_type ft = st->fields[fi].type;
                if (ft.pointer) { gf(&c, "    uint %s;\n", st->fields[fi].name); continue; }
                if (tname(&c, &ft, ftn, sizeof ftn) != 0) goto fail;
                if (st->fields[fi].array_len > 0)
                    gf(&c, "    %s %s[%d];\n", ftn, st->fields[fi].name,
                       st->fields[fi].array_len);
                else
                    gf(&c, "    %s %s;\n", ftn, st->fields[fi].name);
            }
            gf(&c, "};\n\n");
        }
    }
    {
        size_t main_off = c.len;
        gf(&c, "void main()\n{\n");
        if (kernel->body && kernel->body->kind == S_BLOCK) {
            int k;
            for (k = 0; k < kernel->body->nbody; k++)
                if (estmt(&c, kernel->body->body[k], 1) != 0) goto fail;
        } else if (kernel->body) {
            if (estmt(&c, kernel->body, 1) != 0) goto fail;
        }
        gf(&c, "}\n");

        if (!c.declined && (c.uses_byte_perm || c.dp4a_mask)) {
            gctx hc;
            memset(&hc, 0, sizeof hc);
            if (c.uses_byte_perm) {
                gf(&hc,
                   "uint kfe_prmt_b(uint a, uint b, uint sel) {\n"
                   "    uint idx = sel & 7u;\n"
                   "    uint w = (idx < 4u) ? a : b;\n"
                   "    uint v = (w >> ((idx & 3u) * 8u)) & 0xffu;\n"
                   "    return ((sel & 8u) != 0u) ? (((v & 0x80u) != 0u) ? 0xffu : 0u) : v;\n"
                   "}\n"
                   "uint kfe_byte_perm(uint a, uint b, uint s) {\n"
                   "    return kfe_prmt_b(a, b, s & 15u) |\n"
                   "           (kfe_prmt_b(a, b, (s >> 4u) & 15u) << 8u) |\n"
                   "           (kfe_prmt_b(a, b, (s >> 8u) & 15u) << 16u) |\n"
                   "           (kfe_prmt_b(a, b, (s >> 12u) & 15u) << 24u);\n"
                   "}\n\n");
            }
            if (c.dp4a_mask & 8) {
                gf(&hc,
                   "uint kfe_pack_b4(uvec4 v) {\n"
                   "    return (v.x & 0xffu) | ((v.y & 0xffu) << 8u) |\n"
                   "           ((v.z & 0xffu) << 16u) | ((v.w & 0xffu) << 24u);\n"
                   "}\n");
            }
            if (c.dp4a_mask & 1) {
                gf(&hc,
                   "int kfe_dp4a_ss(uint a, uint b, int c) {\n"
                   "    int sa = int(a), sb = int(b);\n"
                   "    return c + bitfieldExtract(sa, 0, 8) * bitfieldExtract(sb, 0, 8)\n"
                   "             + bitfieldExtract(sa, 8, 8) * bitfieldExtract(sb, 8, 8)\n"
                   "             + bitfieldExtract(sa, 16, 8) * bitfieldExtract(sb, 16, 8)\n"
                   "             + bitfieldExtract(sa, 24, 8) * bitfieldExtract(sb, 24, 8);\n"
                   "}\n");
            }
            if (c.dp4a_mask & 2) {
                gf(&hc,
                   "uint kfe_dp4a_uu(uint a, uint b, uint c) {\n"
                   "    return c + bitfieldExtract(a, 0, 8) * bitfieldExtract(b, 0, 8)\n"
                   "             + bitfieldExtract(a, 8, 8) * bitfieldExtract(b, 8, 8)\n"
                   "             + bitfieldExtract(a, 16, 8) * bitfieldExtract(b, 16, 8)\n"
                   "             + bitfieldExtract(a, 24, 8) * bitfieldExtract(b, 24, 8);\n"
                   "}\n");
            }
            if (c.dp4a_mask & 4) {
                gf(&hc,
                   "int kfe_dp4a_su(uint a, uint b, int c) {\n"
                   "    int sa = int(a);\n"
                   "    return c + bitfieldExtract(sa, 0, 8) * int(bitfieldExtract(b, 0, 8))\n"
                   "             + bitfieldExtract(sa, 8, 8) * int(bitfieldExtract(b, 8, 8))\n"
                   "             + bitfieldExtract(sa, 16, 8) * int(bitfieldExtract(b, 16, 8))\n"
                   "             + bitfieldExtract(sa, 24, 8) * int(bitfieldExtract(b, 24, 8));\n"
                   "}\n");
            }
            if (c.dp4a_mask)
                gf(&hc, "\n");
            if (hc.declined || !hc.buf) {
                free(hc.buf);
                goto fail;
            }
            if (c.len + hc.len + 1 > c.cap) {
                size_t nc = c.cap ? c.cap : 1024;
                char *np;
                while (nc < c.len + hc.len + 1) nc *= 2;
                np = (char *)realloc(c.buf, nc);
                if (!np) { free(hc.buf); goto fail; }
                c.buf = np; c.cap = nc;
            }
            memmove(c.buf + main_off + hc.len, c.buf + main_off,
                    c.len - main_off + 1);
            memcpy(c.buf + main_off, hc.buf, hc.len);
            c.len += hc.len;
            free(hc.buf);
        }
    }

    meta->grid_dim_present = (uint16_t)c.grid_dim_present;
    meta->block_dim_present = (uint16_t)c.block_dim_present;
    meta->null_mask_present = (uint16_t)c.null_mask_present;
    meta->uses_shuffle = (uint16_t)c.uses_shuffle;

    if (c.declined) goto fail;
    /* Success with a non-fatal diagnostic: the 64->32 narrowing is declared
     * here so it can never pass as a silent width change. */
    if (err && errsz) {
        if (c.narrow)
            snprintf(err, errsz, "%s: narrowed %s%s to 32-bit (no int64/fp64 lowering)",
                     kernel->name,
                     (c.narrow & 1) ? "int64" : "",
                     (c.narrow & 2) ? ((c.narrow & 1) ? "+fp64" : "fp64") : "");
        if (c.shfl_drop)
            snprintf(err, errsz, "%s: shuffle %s%s not provable at compile time; "
                     "plain subgroup shuffle kept (warp_shuffle)",
                     kernel->name,
                     (c.shfl_drop & 1) ? "mask" : "",
                     (c.shfl_drop & 2) ? ((c.shfl_drop & 1) ? "+width" : "width") : "");
        if (c.div_shfl)
            snprintf(err, errsz, "%s: shuffle lowered in lane-divergent flow "
                     "(divergent_shuffle; convergence not guaranteed)",
                     kernel->name);
    }
    return c.buf;

fail:
    if (err && errsz)
        snprintf(err, errsz, "%s: %s", kernel->name, c.err[0] ? c.err : "unsupported");
    free(c.buf);
    return NULL;
}

/* ---- binary sidecar -------------------------------------------------------- */
/* Layout: kmeta_header, kernel_count kmeta_kernel records, then the GLSL
 * payload (each shader NUL-terminated and padded to 4 bytes; glsl_offset is
 * relative to the payload start).  Single pass: kudacc_glsl_kernel rewrites
 * call nodes in place while hoisting, so a kernel must never be emitted
 * twice from the same AST. */
uint8_t *kudacc_glsl_sidecar_ex(kfe_program *prog, size_t *out_bytes,
                                char *err, size_t errsz,
                                struct kudacc_decline **declines,
                                int *ndeclines,
                                char *notes, size_t notessz,
                                unsigned profile)
{
    struct kmeta_kernel *recs = NULL;
    char **texts = NULL;
    size_t *lens = NULL;
    uint8_t *out = NULL;
    size_t payload = 0, total, off;
    int i, nk = 0, cap, nd = 0;
    char first_err[256];
    struct kudacc_decline *dl = NULL;

    if (err && errsz) err[0] = '\0';
    if (notes && notessz) notes[0] = '\0';
    if (out_bytes) *out_bytes = 0;
    if (declines) *declines = NULL;
    if (ndeclines) *ndeclines = 0;
    if (!prog) return NULL;
    first_err[0] = '\0';

    cap = prog->nfuncs > 0 ? prog->nfuncs : 1;
    recs = (struct kmeta_kernel *)calloc((size_t)cap, sizeof(*recs));
    texts = (char **)calloc((size_t)cap, sizeof(*texts));
    lens = (size_t *)calloc((size_t)cap, sizeof(*lens));
    if (!recs || !texts || !lens) {
        if (err && errsz) snprintf(err, errsz, "out of memory (sidecar)");
        goto fail;
    }

    for (i = 0; i < prog->nfuncs; i++) {
        kfe_function *f = prog->funcs[i];
        char *text;
        if (!f || !f->is_kernel) continue;
        if (err && errsz) err[0] = '\0';
        text = kudacc_glsl_kernel(prog, f, &recs[nk], err, errsz, profile);
        if (!text) {
            if (!first_err[0] && err)
                snprintf(first_err, sizeof first_err, "%s", err);
            if (declines) {
                struct kudacc_decline *np = (struct kudacc_decline *)realloc(
                    dl, (size_t)(nd + 1) * sizeof(*np));
                if (!np) {
                    if (err && errsz)
                        snprintf(err, errsz, "out of memory (declines)");
                    goto fail;
                }
                dl = np;
                memset(&dl[nd], 0, sizeof dl[nd]);
                snprintf(dl[nd].name, sizeof dl[nd].name, "%s", f->name);
                snprintf(dl[nd].reason, sizeof dl[nd].reason, "%s",
                         err && err[0] ? err : "unsupported");
                nd++;
            }
            if (err && errsz) err[0] = '\0';
            continue;   /* out-of-subset kernel: skip unless all decline */
        }
        texts[nk] = text;
        lens[nk] = strlen(text);
        if (notes && notessz && err && err[0]) {
            size_t used = strlen(notes);
            if (used + 2 < notessz)
                snprintf(notes + used, notessz - used, "%s%s",
                         used ? "\n" : "", err);
            err[0] = '\0';
        }
        payload += (lens[nk] + 1 + 3) & ~(size_t)3;
        nk++;
    }
    if (nk == 0) {
        if (err && errsz)
            snprintf(err, errsz, "%s", first_err[0] ? first_err :
                     "no compilable __global__ kernel");
        goto fail;
    }

    total = sizeof(struct kmeta_header) +
            (size_t)nk * sizeof(struct kmeta_kernel) + payload;
    out = (uint8_t *)calloc(1, total);
    if (!out) {
        if (err && errsz) snprintf(err, errsz, "out of memory (sidecar)");
        goto fail;
    }
    {
        struct kmeta_header h;
        memset(&h, 0, sizeof h);
        h.magic = KMETA_MAGIC;
        h.version = KMETA_VERSION;
        h.header_bytes = (uint32_t)sizeof h;
        h.kernel_count = (uint32_t)nk;
        h.total_bytes = (uint32_t)total;
        memcpy(out, &h, sizeof h);
    }
    off = 0;
    for (i = 0; i < nk; i++) {
        recs[i].glsl_offset = (uint32_t)off;
        recs[i].glsl_bytes = (uint32_t)lens[i];
        memcpy(out + sizeof(struct kmeta_header) +
               (size_t)i * sizeof(struct kmeta_kernel),
               &recs[i], sizeof recs[i]);
        memcpy(out + sizeof(struct kmeta_header) +
               (size_t)nk * sizeof(struct kmeta_kernel) + off,
               texts[i], lens[i]);   /* calloc zeroed: NUL + padding */
        off += (lens[i] + 1 + 3) & ~(size_t)3;
    }
    for (i = 0; i < nk; i++) free(texts[i]);
    free(recs); free(texts); free(lens);
    recs = NULL; texts = NULL; lens = NULL; nk = 0;

    /* Fail-closed producer gate: the sidecar must satisfy the semantic
     * contract (kmeta_contract.h C01..C15) before any backend sees it. */
    {
        struct kmeta_contract_report rep;
        if (kmeta_contract_check(out, total, &rep) != 0) {
            char det[256];
            kmeta_contract_format(&rep, det, sizeof det);
            if (err && errsz)
                snprintf(err, errsz, "kmeta contract violation: %s", det);
            goto fail;
        }
    }
    if (out_bytes) *out_bytes = total;
    if (declines) *declines = dl; else free(dl);
    if (ndeclines) *ndeclines = nd;
    return out;

fail:
    for (i = 0; i < nk; i++) free(texts[i]);
    free(recs); free(texts); free(lens);
    free(out);
    free(dl);
    return NULL;
}

uint8_t *kudacc_glsl_sidecar(kfe_program *prog, size_t *out_bytes,
                             char *err, size_t errsz)
{
    return kudacc_glsl_sidecar_ex(prog, out_bytes, err, errsz, NULL, NULL,
                                NULL, 0, KMETA_GLSL_ES310);
}
