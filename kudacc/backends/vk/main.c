/*
 * backends/vk/main.c - kudacc-vk: portable Vulkan 1.1 SPIR-V backend for kudacc.
 *
 * Consumes the kmeta sidecar emitted by kudacc (GLSL ES 3.10 + parameter/shape
 * metadata), validates it against the kmeta semantic contract (C01..C15),
 * rewrites each compute shader to Vulkan 1.1 GLSL 450 (with specialization-
 * constant local_size and a single layout(push_constant) block), compiles via
 * glslc to SPIR-V, and packs a portable KVK1 image (.kvk) for any Vulkan 1.1
 * compute device.
 *
 * Usage: kudacc-vk <input.kmeta> -o <output.kvk> [--report <file>] [--caps]
 */
#ifdef __APPLE__
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#endif
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "kmeta.h"
#include "kcaps.h"
#include "kmeta_contract.h"
#include "vk_kuda_image.h"

/* Compile-time ABI lock between kmeta.h and the freestanding vk_kuda_image.h */
typedef char vk_kuda_name_abi_ok[(VK_KUDA_NAME_MAX == KMETA_NAME_MAX) ? 1 : -1];
typedef char vk_kuda_params_abi_ok[(VK_KUDA_MAX_PARAMS == KMETA_MAX_PARAMS) ? 1 : -1];
typedef char vk_kuda_ssbo_abi_ok[(VK_KUDA_MAX_SSBO == KMETA_MAX_SSBO) ? 1 : -1];
typedef char vk_kuda_param_size_ok[(sizeof(struct vk_kuda_param) == sizeof(struct kmeta_param)) ? 1 : -1];
typedef char vk_kuda_param_layout_ok[
    (offsetof(struct vk_kuda_param, ordinal) == offsetof(struct kmeta_param, ordinal) &&
     offsetof(struct vk_kuda_param, kind) == offsetof(struct kmeta_param, kind) &&
     offsetof(struct vk_kuda_param, size) == offsetof(struct kmeta_param, size) &&
     offsetof(struct vk_kuda_param, offset) == offsetof(struct kmeta_param, offset) &&
     offsetof(struct vk_kuda_param, elem_size) == offsetof(struct kmeta_param, elem_size) &&
     offsetof(struct vk_kuda_param, elem_base) == offsetof(struct kmeta_param, elem_base) &&
     offsetof(struct vk_kuda_param, flags) == offsetof(struct kmeta_param, flags) &&
     offsetof(struct vk_kuda_param, binding) == offsetof(struct kmeta_param, binding) &&
     offsetof(struct vk_kuda_param, uniform_dword) == offsetof(struct kmeta_param, uniform_dword) &&
     offsetof(struct vk_kuda_param, reserved) == offsetof(struct kmeta_param, reserved)) ? 1 : -1];

struct strbuf {
    char  *data;
    size_t len;
    size_t cap;
};

static void sb_append(struct strbuf *sb, const char *s, size_t n)
{
    if (sb->len + n + 1 > sb->cap) {
        size_t ncap = sb->cap ? sb->cap * 2 : 4096;
        while (ncap < sb->len + n + 1) ncap *= 2;
        char *p = (char *)realloc(sb->data, ncap);
        if (!p) { fprintf(stderr, "kudacc-vk: out of memory\n"); exit(1); }
        sb->data = p;
        sb->cap = ncap;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sb_puts(struct strbuf *sb, const char *s)
{
    sb_append(sb, s, strlen(s));
}

static uint8_t *read_file(const char *path, size_t *out_n)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "kudacc-vk: cannot read %s: %s\n", path, strerror(errno)); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) { fprintf(stderr, "kudacc-vk: cannot size %s\n", path); exit(1); }
    uint8_t *buf = (uint8_t *)malloc((size_t)n + 1);
    if (!buf) { fprintf(stderr, "kudacc-vk: out of memory\n"); exit(1); }
    if (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "kudacc-vk: short read %s\n", path);
        exit(1);
    }
    buf[n] = 0;
    fclose(f);
    *out_n = (size_t)n;
    return buf;
}

static void write_file(const char *path, const void *buf, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "kudacc-vk: cannot write %s: %s\n", path, strerror(errno)); exit(1); }
    if (n > 0 && fwrite(buf, 1, n, f) != n) {
        fprintf(stderr, "kudacc-vk: short write %s\n", path);
        exit(1);
    }
    fclose(f);
}

static int parse_uniform_decl(const char *line, char *type_out, size_t tsz,
                              char *name_out, size_t nsz)
{
    const char *p = line;
    while (*p == ' ' || *p == '\t') p++;
    if (strncmp(p, "uniform", 7) != 0 || !isspace((unsigned char)p[7]))
        return 0;
    p += 7;
    while (isspace((unsigned char)*p)) p++;
    const char *ts = p;
    while (*p && (isalnum((unsigned char)*p) || *p == '_')) p++;
    size_t tl = (size_t)(p - ts);
    if (tl == 0 || tl >= tsz) return 0;
    memcpy(type_out, ts, tl);
    type_out[tl] = '\0';

    while (isspace((unsigned char)*p)) p++;
    const char *ns = p;
    while (*p && (isalnum((unsigned char)*p) || *p == '_')) p++;
    size_t nl = (size_t)(p - ns);
    if (nl == 0 || nl >= nsz) return 0;
    memcpy(name_out, ns, nl);
    name_out[nl] = '\0';

    while (isspace((unsigned char)*p)) p++;
    return *p == ';';
}

static int classify_pc_field(const char *name, uint16_t *kind_out, uint16_t *ord_out)
{
    *ord_out = 0;
    if (!strcmp(name, "u_gdimx"))     { *kind_out = VK_KUDA_PC_GDIM_X; return 1; }
    if (!strcmp(name, "u_gdimy"))     { *kind_out = VK_KUDA_PC_GDIM_Y; return 1; }
    if (!strcmp(name, "u_gdimz"))     { *kind_out = VK_KUDA_PC_GDIM_Z; return 1; }
    if (!strcmp(name, "u_bdimx"))     { *kind_out = VK_KUDA_PC_BDIM_X; return 1; }
    if (!strcmp(name, "u_bdimy"))     { *kind_out = VK_KUDA_PC_BDIM_Y; return 1; }
    if (!strcmp(name, "u_bdimz"))     { *kind_out = VK_KUDA_PC_BDIM_Z; return 1; }
    if (!strcmp(name, "u_null_mask")) { *kind_out = VK_KUDA_PC_NULL_MASK; return 1; }
    if (name[0] == 'p' && isdigit((unsigned char)name[1])) {
        char *end = NULL;
        unsigned long v = strtoul(name + 1, &end, 10);
        if (end && *end == '\0' && v < KMETA_MAX_PARAMS) {
            *kind_out = VK_KUDA_PC_SCALAR;
            *ord_out = (uint16_t)v;
            return 1;
        }
    }
    return 0;
}

/*
 * Rewrite standard 5-step warp-32 subgroup reduction loops:
 *     for (int sX = 16; (sX != 0); (sX >>= 1))   [or (sX > 0)]
 *     {
 *         sY += subgroupShuffle{Down,Xor}(sY, uint(sX));
 *         // or: sY = {max,min}(sY, subgroupShuffle{Down,Xor}(sY, uint(sX)));
 *         // or 2-stmt temp form (incl. block_reduce with immutable const flag 0/1)
 *     }
 * into `subgroup{Add,Max,Min}(sY)` when `gl_SubgroupSize == 32u`, keeping the
 * original shuffle loop for other subgroup widths (e.g. wave64) so two warps
 * are never merged together.  Because `gl_SubgroupSize` is subgroup-uniform,
 * GPU drivers constant-fold the branch to zero overhead on 32-wide hardware.
 */
static int is_ident_char(char c)
{
    return isalnum((unsigned char)c) || c == '_';
}

static int is_simple_ident(const char *s)
{
    if (!s || !(isalpha((unsigned char)s[0]) || s[0] == '_')) return 0;
    for (const char *p = s + 1; *p; p++) {
        if (!is_ident_char(*p)) return 0;
    }
    return 1;
}

static int match_shfl_for_hdr(const char *t, char iv[32])
{
    if (strncmp(t, "for (int ", 9) != 0) return 0;
    const char *p = t + 9;
    size_t n = 0;
    while (*p && *p != ' ' && n + 1 < 32) iv[n++] = *p++;
    if (n == 0) return 0;
    iv[n] = '\0';
    if (!is_simple_ident(iv)) return 0;
    char pat1[128], pat2[128];
    snprintf(pat1, sizeof pat1, "for (int %s = 16; (%s != 0); (%s >>= 1))", iv, iv, iv);
    snprintf(pat2, sizeof pat2, "for (int %s = 16; (%s > 0); (%s >>= 1))", iv, iv, iv);
    return (strcmp(t, pat1) == 0 || strcmp(t, pat2) == 0);
}

/* Single-assignment immutable integer constants (0 or 1) across the shader body.
 * A variable qualifies only if it is written exactly once in the entire body,
 * never mutated (++ / -- / compound assign / re-assigned), and its sole RHS is
 * literal 0, literal 1, or a copy of another immutable constant 0/1. */
struct const_int_entry {
    char name[64];
    char src[64];  /* non-empty for `int name = src;` before resolution */
    int  val;      /* -1 unknown, 0 or 1 resolved */
    int  writes;
    int  poison;
};

struct const_int_tab {
    struct const_int_entry *e;
    size_t n;
    size_t cap;
};

static struct const_int_entry *ci_get(struct const_int_tab *tab, const char *name, int create)
{
    for (size_t i = 0; i < tab->n; i++) {
        if (strcmp(tab->e[i].name, name) == 0) return &tab->e[i];
    }
    if (!create) return NULL;
    if (tab->n == tab->cap) {
        size_t ncap = tab->cap ? tab->cap * 2 : 64;
        struct const_int_entry *ne = (struct const_int_entry *)realloc(
            tab->e, ncap * sizeof(*ne));
        if (!ne) { fprintf(stderr, "kudacc-vk: out of memory\n"); exit(1); }
        tab->e = ne;
        tab->cap = ncap;
    }
    struct const_int_entry *ent = &tab->e[tab->n++];
    memset(ent, 0, sizeof *ent);
    snprintf(ent->name, sizeof ent->name, "%s", name);
    ent->val = -1;
    return ent;
}

static int ci_is_assign_op(const char *p)
{
    while (*p == ' ' || *p == '\t') p++;
    if (p[0] == '=' && p[1] != '=') return 1;
    if ((p[0] == '+' && p[1] == '+') || (p[0] == '-' && p[1] == '-')) return 1;
    if ((p[0] == '+' || p[0] == '-' || p[0] == '*' || p[0] == '/' ||
         p[0] == '%' || p[0] == '&' || p[0] == '|' || p[0] == '^') && p[1] == '=')
        return 1;
    if ((p[0] == '<' && p[1] == '<' && p[2] == '=') ||
        (p[0] == '>' && p[1] == '>' && p[2] == '='))
        return 1;
    return 0;
}

static void ci_collect(struct const_int_tab *tab, char *const *lines, size_t nlines)
{
    /* Pass 1: record simple `int name = (0|1|src);` declarations */
    for (size_t i = 0; i < nlines; i++) {
        const char *t = lines[i];
        while (*t == ' ' || *t == '\t') t++;
        if (strncmp(t, "int ", 4) == 0) {
            const char *p = t + 4;
            while (*p == ' ' || *p == '\t') p++;
            const char *ns = p;
            while (is_ident_char(*p)) p++;
            size_t nl = (size_t)(p - ns);
            if (nl > 0 && nl < 64) {
                char name[64];
                memcpy(name, ns, nl);
                name[nl] = '\0';
                while (*p == ' ' || *p == '\t') p++;
                if (is_simple_ident(name) && p[0] == '=' && p[1] != '=') {
                    p++;
                    while (*p == ' ' || *p == '\t') p++;
                    const char *rs = p;
                    while (is_ident_char(*p)) p++;
                    size_t rl = (size_t)(p - rs);
                    while (*p == ' ' || *p == '\t') p++;
                    struct const_int_entry *ent = ci_get(tab, name, 1);
                    if (rl > 0 && rl < 64 && *p == ';') {
                        char rhs[64];
                        memcpy(rhs, rs, rl);
                        rhs[rl] = '\0';
                        if (strcmp(rhs, "0") == 0)      ent->val = 0;
                        else if (strcmp(rhs, "1") == 0) ent->val = 1;
                        else if (is_simple_ident(rhs))  snprintf(ent->src, sizeof ent->src, "%s", rhs);
                        else                            ent->poison = 1;
                    } else {
                        ent->poison = 1;
                    }
                }
            }
        }
    }

    /* Pass 2: count every write/mutation to tracked identifiers across the whole body */
    for (size_t i = 0; i < nlines; i++) {
        const char *s = lines[i];
        for (const char *p = s; *p; ) {
            if (isalpha((unsigned char)*p) || *p == '_') {
                const char *id_start = p;
                while (is_ident_char(*p)) p++;
                size_t len = (size_t)(p - id_start);
                if (len < 64) {
                    char id[64];
                    memcpy(id, id_start, len);
                    id[len] = '\0';
                    struct const_int_entry *ent = ci_get(tab, id, 0);
                    if (ent) {
                        int mut = ci_is_assign_op(p);
                        if (!mut) {
                            const char *q = id_start;
                            while (q > s && (q[-1] == ' ' || q[-1] == '\t')) q--;
                            if (q >= s + 2 &&
                                ((q[-2] == '+' && q[-1] == '+') ||
                                 (q[-2] == '-' && q[-1] == '-')))
                                mut = 1;
                        }
                        if (mut) ent->writes++;
                    }
                }
            } else {
                p++;
            }
        }
    }

    for (size_t i = 0; i < tab->n; i++) {
        if (tab->e[i].writes != 1) tab->e[i].poison = 1;
    }

    /* Pass 3: fixed-point propagation through immutable copies `int dst = src;` */
    for (int changed = 1; changed; ) {
        changed = 0;
        for (size_t i = 0; i < tab->n; i++) {
            struct const_int_entry *ent = &tab->e[i];
            if (ent->poison || ent->val >= 0 || !ent->src[0]) continue;
            struct const_int_entry *src = ci_get(tab, ent->src, 0);
            if (!src || src->poison) {
                ent->poison = 1;
                changed = 1;
            } else if (src->val >= 0) {
                ent->val = src->val;
                changed = 1;
            }
        }
    }
}

static int ci_lookup(const struct const_int_tab *tab, const char *name)
{
    for (size_t i = 0; i < tab->n; i++) {
        if (strcmp(tab->e[i].name, name) == 0)
            return tab->e[i].poison ? -1 : tab->e[i].val;
    }
    return -1;
}

/* Match single-statement reduction body:
 *   acc += subgroupShuffle{Down,Xor}(acc, uint(iv));
 *   acc = {max,min}(acc, subgroupShuffle{Down,Xor}(acc, uint(iv)));
 *   acc = {max,min}(subgroupShuffle{Down,Xor}(acc, uint(iv)), acc);
 * Returns op name ("subgroupAdd" / "subgroupMax" / "subgroupMin") or NULL. */
static const char *match_shfl_single_stmt(const char *t, const char *iv, char acc[64])
{
    static const char *const shfl_fns[2] = { "subgroupShuffleDown", "subgroupShuffleXor" };
    char pat[256];

    const char *peq = strstr(t, " += subgroupShuffle");
    if (peq) {
        size_t an = (size_t)(peq - t);
        if (an > 0 && an < 64) {
            memcpy(acc, t, an);
            acc[an] = '\0';
            if (is_simple_ident(acc)) {
                for (int s = 0; s < 2; s++) {
                    snprintf(pat, sizeof pat, "%s += %s(%s, uint(%s));",
                             acc, shfl_fns[s], acc, iv);
                    if (strcmp(t, pat) == 0) return "subgroupAdd";
                }
            }
        }
    }

    const char *eq = strstr(t, " = ");
    if (eq) {
        size_t an = (size_t)(eq - t);
        if (an > 0 && an < 64) {
            memcpy(acc, t, an);
            acc[an] = '\0';
            if (is_simple_ident(acc)) {
                static const char *const fn_ops[2] = { "max", "min" };
                static const char *const sg_ops[2] = { "subgroupMax", "subgroupMin" };
                for (int o = 0; o < 2; o++) {
                    for (int s = 0; s < 2; s++) {
                        snprintf(pat, sizeof pat, "%s = %s(%s, %s(%s, uint(%s)));",
                                 acc, fn_ops[o], acc, shfl_fns[s], acc, iv);
                        if (strcmp(t, pat) == 0) return sg_ops[o];
                        snprintf(pat, sizeof pat, "%s = %s(%s(%s, uint(%s)), %s);",
                                 acc, fn_ops[o], shfl_fns[s], acc, iv, acc);
                        if (strcmp(t, pat) == 0) return sg_ops[o];
                    }
                }
            }
        }
    }
    return NULL;
}

/* Match 2-statement reduction body using a loop-local temporary:
 *   <type> tmp = subgroupShuffle{Down,Xor}(acc, uint(iv));
 *   acc = {max,min}(acc, tmp);
 *   // or acc += tmp; / acc = (acc + tmp);
 *   // or acc = ((flag != 0) ? {max,min}(acc, tmp) : (acc + tmp));  (const flag 0/1)
 * Returns op name ("subgroupAdd" / "subgroupMax" / "subgroupMin") or NULL. */
static const char *match_shfl_pair_stmt(const char *t1, const char *t2, const char *iv,
                                        const struct const_int_tab *ci, char acc[64])
{
    static const char *const types[3] = { "float ", "int ", "uint " };
    static const char *const shfl_fns[2] = { "subgroupShuffleDown(", "subgroupShuffleXor(" };
    const char *p = NULL;
    for (int i = 0; i < 3; i++) {
        size_t tl = strlen(types[i]);
        if (strncmp(t1, types[i], tl) == 0) { p = t1 + tl; break; }
    }
    if (!p) return NULL;

    const char *eq = strstr(p, " = ");
    if (!eq) return NULL;
    size_t tn = (size_t)(eq - p);
    if (tn == 0 || tn >= 64) return NULL;
    char tmp[64];
    memcpy(tmp, p, tn);
    tmp[tn] = '\0';
    if (!is_simple_ident(tmp)) return NULL;

    const char *rhs = eq + 3;
    const char *arg = NULL;
    for (int s = 0; s < 2; s++) {
        size_t fl = strlen(shfl_fns[s]);
        if (strncmp(rhs, shfl_fns[s], fl) == 0) { arg = rhs + fl; break; }
    }
    if (!arg) return NULL;

    const char *comma = strchr(arg, ',');
    if (!comma) return NULL;
    size_t an = (size_t)(comma - arg);
    if (an == 0 || an >= 64) return NULL;
    memcpy(acc, arg, an);
    acc[an] = '\0';
    if (!is_simple_ident(acc) || strcmp(acc, tmp) == 0) return NULL;

    char tail[96];
    snprintf(tail, sizeof tail, ", uint(%s));", iv);
    if (strcmp(comma, tail) != 0) return NULL;

    char pat[256];
    snprintf(pat, sizeof pat, "%s += %s;", acc, tmp);
    if (strcmp(t2, pat) == 0) return "subgroupAdd";
    snprintf(pat, sizeof pat, "%s = (%s + %s);", acc, acc, tmp);
    if (strcmp(t2, pat) == 0) return "subgroupAdd";
    snprintf(pat, sizeof pat, "%s = max(%s, %s);", acc, acc, tmp);
    if (strcmp(t2, pat) == 0) return "subgroupMax";
    snprintf(pat, sizeof pat, "%s = max(%s, %s);", acc, tmp, acc);
    if (strcmp(t2, pat) == 0) return "subgroupMax";
    snprintf(pat, sizeof pat, "%s = min(%s, %s);", acc, acc, tmp);
    if (strcmp(t2, pat) == 0) return "subgroupMin";
    snprintf(pat, sizeof pat, "%s = min(%s, %s);", acc, tmp, acc);
    if (strcmp(t2, pat) == 0) return "subgroupMin";

    /* Constant-flag block_reduce form:
     *   acc = ((flag != 0) ? max(acc, tmp) : (acc + tmp));
     *   acc = ((flag != 0) ? min(acc, tmp) : (acc + tmp)); */
    char prefix[96];
    snprintf(prefix, sizeof prefix, "%s = ((", acc);
    size_t plen = strlen(prefix);
    if (strncmp(t2, prefix, plen) == 0) {
        const char *fs = t2 + plen;
        const char *fe = strstr(fs, " != 0) ? ");
        if (fe && (size_t)(fe - fs) > 0 && (size_t)(fe - fs) < 64) {
            char flag[64];
            memcpy(flag, fs, (size_t)(fe - fs));
            flag[fe - fs] = '\0';
            if (is_simple_ident(flag)) {
                int fval = ci_lookup(ci, flag);
                if (fval == 0 || fval == 1) {
                    const char *rest = fe + 9;
                    char want_max[192], want_min[192];
                    snprintf(want_max, sizeof want_max, "max(%s, %s) : (%s + %s));",
                             acc, tmp, acc, tmp);
                    snprintf(want_min, sizeof want_min, "min(%s, %s) : (%s + %s));",
                             acc, tmp, acc, tmp);
                    if (strcmp(rest, want_max) == 0)
                        return fval ? "subgroupMax" : "subgroupAdd";
                    if (strcmp(rest, want_min) == 0)
                        return fval ? "subgroupMin" : "subgroupAdd";
                }
            }
        }
    }
    return NULL;
}

static char *rewrite_glsl_intrinsics(const char *src)
{
    if (!src) return NULL;
    struct strbuf sb = {NULL, 0, 0};
    const char *p = src;
    while (*p) {
        if (!strncmp(p, "__intrinsic_ffma(", 17)) {
            sb_puts(&sb, "fma(");
            p += 17;
        } else if (!strncmp(p, "__intrinsic_expf(", 17)) {
            sb_puts(&sb, "exp(");
            p += 17;
        } else {
            sb_append(&sb, p, 1);
            p++;
        }
    }
    return sb.data;
}

static char *rewrite_subgroup_arith(const char *body, int *out_used)
{
    *out_used = 0;
    if (getenv("KUDACC_VK_NO_SUBGROUP_ADD") ||
        getenv("KUDACC_VK_NO_SUBGROUP_ARITH") || !body) {
        char *cp = (char *)malloc((body ? strlen(body) : 0) + 1);
        if (cp) strcpy(cp, body ? body : "");
        return cp;
    }

    size_t cap = 256, nlines = 0;
    char **lines = (char **)malloc(cap * sizeof(*lines));
    const char *p = body;
    while (*p) {
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        if (nlines == cap) { cap *= 2; lines = (char **)realloc(lines, cap * sizeof(*lines)); }
        lines[nlines] = (char *)malloc(len + 1);
        memcpy(lines[nlines], p, len);
        lines[nlines][len] = '\0';
        nlines++;
        p = nl ? nl + 1 : p + len;
    }

    struct const_int_tab ci = {NULL, 0, 0};
    ci_collect(&ci, lines, nlines);

    struct strbuf sb = {NULL, 0, 0};
    for (size_t i = 0; i < nlines; i++) {
        const char *t0 = lines[i];
        while (*t0 == ' ' || *t0 == '\t') t0++;
        char iv[32], acc[64];
        const char *sg_op = NULL;
        size_t span = 0;
        if (match_shfl_for_hdr(t0, iv)) {
            if (i + 3 < nlines) {
                const char *t1 = lines[i + 1]; while (*t1 == ' ' || *t1 == '\t') t1++;
                const char *t2 = lines[i + 2]; while (*t2 == ' ' || *t2 == '\t') t2++;
                const char *t3 = lines[i + 3]; while (*t3 == ' ' || *t3 == '\t') t3++;
                if (strcmp(t1, "{") == 0 && strcmp(t3, "}") == 0) {
                    sg_op = match_shfl_single_stmt(t2, iv, acc);
                    if (sg_op) span = 4;
                }
            }
            if (!sg_op && i + 4 < nlines) {
                const char *t1 = lines[i + 1]; while (*t1 == ' ' || *t1 == '\t') t1++;
                const char *t2 = lines[i + 2]; while (*t2 == ' ' || *t2 == '\t') t2++;
                const char *t3 = lines[i + 3]; while (*t3 == ' ' || *t3 == '\t') t3++;
                const char *t4 = lines[i + 4]; while (*t4 == ' ' || *t4 == '\t') t4++;
                if (strcmp(t1, "{") == 0 && strcmp(t4, "}") == 0) {
                    sg_op = match_shfl_pair_stmt(t2, t3, iv, &ci, acc);
                    if (sg_op) span = 5;
                }
            }
        }
        if (sg_op && span > 0) {
            size_t ind = (size_t)(t0 - lines[i]);
            sb_append(&sb, lines[i], ind);
            sb_puts(&sb, "if (gl_SubgroupSize == 32u) { ");
            sb_puts(&sb, acc);
            sb_puts(&sb, " = ");
            sb_puts(&sb, sg_op);
            sb_puts(&sb, "(");
            sb_puts(&sb, acc);
            sb_puts(&sb, "); } else {\n");
            for (size_t k = 0; k < span; k++) {
                sb_puts(&sb, lines[i + k]);
                sb_puts(&sb, "\n");
            }
            sb_append(&sb, lines[i], ind);
            sb_puts(&sb, "}\n");
            *out_used = 1;
            i += span - 1;
            continue;
        }
        sb_puts(&sb, lines[i]);
        sb_puts(&sb, "\n");
    }

    free(ci.e);
    for (size_t i = 0; i < nlines; i++) free(lines[i]);
    free(lines);
    return sb.data;
}

/* Transform GLSL ES 3.10 compute shader from kudacc -> Vulkan 1.1 GLSL 450 */
static char *transform_glsl_to_vulkan(const char *glsl, size_t glsl_len,
                                      struct vk_kuda_kernel *rec)
{
    struct strbuf head = {NULL, 0, 0}, pc = {NULL, 0, 0}, body = {NULL, 0, 0};
    const char *p = glsl;
    const char *end = glsl + glsl_len;
    int in_body = 0;

    rec->pc_count = 0;
    rec->pc_bytes = 0;

    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        size_t llen = nl ? (size_t)(nl - p) : (size_t)(end - p);
        char *line = (char *)malloc(llen + 1);
        if (!line) exit(1);
        memcpy(line, p, llen);
        line[llen] = '\0';
        p = nl ? nl + 1 : end;

        const char *trim = line;
        while (*trim == ' ' || *trim == '\t') trim++;

        if (!in_body) {
            char utype[64], uname[64];
            if (!strcmp(trim, "#version 310 es") || !strcmp(trim, "#version 320 es")) {
                sb_puts(&head, "#version 450\n");
                free(line);
                continue;
            }
            if (!strncmp(trim, "precision ", 10)) {
                free(line);
                continue;
            }
            if (!strncmp(trim, "layout(local_size_x", 19)) {
                sb_puts(&head,
                        "layout(local_size_x_id = 0, local_size_y_id = 1, "
                        "local_size_z_id = 2) in;\n");
                free(line);
                continue;
            }
            if (!strncmp(trim, "layout(std430, binding =", 24)) {
                sb_puts(&head, "layout(set = 0, std430, binding =");
                sb_puts(&head, trim + 24);
                sb_puts(&head, "\n");
                free(line);
                continue;
            }
            if (parse_uniform_decl(trim, utype, sizeof utype, uname, sizeof uname)) {
                uint16_t kind = 0, ord = 0;
                if (!classify_pc_field(uname, &kind, &ord)) {
                    fprintf(stderr, "kudacc-vk: %s: unknown uniform '%s'\n", rec->name, uname);
                    exit(1);
                }
                if (rec->pc_count >= VK_KUDA_MAX_PC) {
                    fprintf(stderr, "kudacc-vk: %s: too many push-constant fields (>%u)\n",
                            rec->name, VK_KUDA_MAX_PC);
                    exit(1);
                }
                struct vk_kuda_pc_field *f = &rec->pc_fields[rec->pc_count++];
                f->kind = kind;
                f->param_ordinal = ord;
                f->offset = (uint16_t)rec->pc_bytes;
                f->size = 4;
                rec->pc_bytes += 4;
                sb_puts(&pc, "    ");
                sb_puts(&pc, utype);
                sb_puts(&pc, " ");
                sb_puts(&pc, uname);
                sb_puts(&pc, ";\n");
                free(line);
                continue;
            }
            if (!strncmp(trim, "void main(", 10)) {
                in_body = 1;
            } else if (trim[0] == '#' || trim[0] == '\0' || !strncmp(trim, "layout(", 7)) {
                sb_append(&head, line, llen);
                sb_puts(&head, "\n");
                free(line);
                continue;
            }
        }

        sb_append(&body, line, llen);
        sb_puts(&body, "\n");
        free(line);
    }

    int used_arith = 0;
    char *intr_body = rewrite_glsl_intrinsics(body.data);
    char *opt_body = rewrite_subgroup_arith(intr_body, &used_arith);
    free(intr_body);

    struct strbuf out = {NULL, 0, 0};
    if (head.len) {
        if (used_arith && !strncmp(head.data, "#version 450\n", 13)) {
            sb_puts(&out, "#version 450\n#extension GL_KHR_shader_subgroup_arithmetic : require\n");
            sb_append(&out, head.data + 13, head.len - 13);
        } else {
            sb_append(&out, head.data, head.len);
        }
    }
    if (pc.len) {
        sb_puts(&out, "layout(push_constant) uniform KudaPC {\n");
        sb_append(&out, pc.data, pc.len);
        sb_puts(&out, "};\n\n");
    }
    if (opt_body) sb_puts(&out, opt_body);

    free(opt_body);
    free(head.data);
    free(pc.data);
    free(body.data);
    return out.data;
}

static pid_t spawn_glslc(const char *glslc_bin, const char *comp_path,
                         const char *spv_path)
{
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        char *const av[] = {
            (char *)glslc_bin,
            "--target-env=vulkan1.1",
            "-O",
            (char *)comp_path,
            "-o",
            (char *)spv_path,
            NULL
        };
        execvp(av[0], av);
        perror("kudacc-vk: exec glslc");
        _exit(127);
    }
    return pid;
}

static uint32_t resolve_vk_jobs(uint32_t kernel_count)
{
    uint32_t jobs = 1;
    const char *env = getenv("KUDACC_VK_JOBS");
    if (env && env[0]) {
        char *end = NULL;
        long v = strtol(env, &end, 10);
        if (end && *end == '\0' && v >= 1) {
            jobs = (v > 64) ? 64u : (uint32_t)v;
        }
    } else {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu > 1) jobs = (ncpu > 16) ? 16u : (uint32_t)ncpu;
    }
    if (kernel_count > 0 && jobs > kernel_count) jobs = kernel_count;
    return jobs ? jobs : 1u;
}

static int compile_all_parallel(const char *glslc_bin,
                                const struct vk_kuda_kernel *recs,
                                char (*comp_paths)[PATH_MAX],
                                char (*spv_paths)[PATH_MAX],
                                uint32_t count)
{
    if (count == 0) return 0;
    uint32_t max_jobs = resolve_vk_jobs(count);
    pid_t *pids = (pid_t *)calloc(count, sizeof(*pids));
    if (!pids) { fprintf(stderr, "kudacc-vk: out of memory\n"); return -1; }

    uint32_t next = 0, active = 0;
    int failed = 0, first_fail = -1, missing_glslc = 0;

    while ((next < count && !failed) || active > 0) {
        while (!failed && next < count && active < max_jobs) {
            pid_t pid = spawn_glslc(glslc_bin, comp_paths[next], spv_paths[next]);
            if (pid < 0) {
                fprintf(stderr, "kudacc-vk: fork failed for kernel '%s': %s\n",
                        recs[next].name, strerror(errno));
                failed = 1;
                first_fail = (int)next;
                break;
            }
            pids[next] = pid;
            next++;
            active++;
        }
        if (active == 0) break;

        int st = 0;
        pid_t done;
        do {
            done = waitpid(-1, &st, 0);
        } while (done < 0 && errno == EINTR);
        if (done < 0) {
            fprintf(stderr, "kudacc-vk: waitpid failed: %s\n", strerror(errno));
            failed = 1;
            break;
        }

        uint32_t slot = count;
        for (uint32_t i = 0; i < next; i++) {
            if (pids[i] == done) { slot = i; break; }
        }
        if (slot == count) continue;
        pids[slot] = 0;
        active--;

        if (WIFEXITED(st) && WEXITSTATUS(st) == 0) {
            unlink(comp_paths[slot]);
        } else {
            failed = 1;
            if (first_fail < 0) {
                first_fail = (int)slot;
                missing_glslc = (WIFEXITED(st) && WEXITSTATUS(st) == 127);
            }
        }
    }

    free(pids);
    if (failed) {
        if (missing_glslc) {
            fprintf(stderr,
                    "kudacc-vk: '%s' not found (install shaderc glslc or set KUDACC_GLSLC)\n",
                    glslc_bin);
        } else if (first_fail >= 0) {
            fprintf(stderr, "kudacc-vk: glslc failed for kernel '%s' (saved at %s)\n",
                    recs[first_fail].name, comp_paths[first_fail]);
        }
        for (uint32_t i = 0; i < count; i++) {
            if ((int)i != first_fail) unlink(comp_paths[i]);
            unlink(spv_paths[i]);
        }
        return -1;
    }
    return 0;
}

/* The single capability declaration for the portable Vulkan 1.1 SPIR-V target.
 * warp_lanes is the CUDA logical warp (32) the source programs against;
 * subgroup_lanes stays 0 because physical subgroup width varies across Vulkan
 * 1.1 devices and is queried via gl_SubgroupSize at runtime.  Optional Vulkan
 * extensions (shaderInt64/shaderFloat64/shaderFloat16) stay hw=0 because they
 * are not guaranteed by core Vulkan 1.1. */
static void emit_caps(void)
{
    struct kcaps c;
    memset(&c, 0, sizeof c);
    c.target = "vulkan";
    c.arch = "spirv1.3";
    c.backend = "kudacc-vk";
    c.container = "kvk";
    c.glsl_profile = "320 es";
    c.pointer_bytes = 8;
    c.param_base = KMETA_PARAM_BASE;
    c.max_params = VK_KUDA_MAX_PARAMS;
    c.max_ssbo = VK_KUDA_MAX_SSBO;
    c.warp_lanes = 32;
    /* 32-bit integer SSBO atomics, device memory barriers, and subgroup
     * shuffle are lowered to Vulkan 1.1 SPIR-V; runtime/tested stay 0 until a
     * target-device parity suite runs in CI. */
    c.feat[KCAP_ATOMICS].hw = 1;
    c.feat[KCAP_ATOMICS].compiler = 1;
    c.feat[KCAP_THREADFENCE].hw = 1;
    c.feat[KCAP_THREADFENCE].compiler = 1;
    c.feat[KCAP_WARP_SHUFFLE].hw = 1;
    c.feat[KCAP_WARP_SHUFFLE].compiler = 1;
    /* Divergent-flow shuffle lowering is a build-time configuration decision,
     * matching kudacc-nv and kudacc-qc. */
    c.feat[KCAP_DIV_SHFL].hw = 1;
    {
        const char *e = getenv("KUDACC_DIV_SHFL");
        c.feat[KCAP_DIV_SHFL].compiler = (e && e[0] == '1') ? 1 : 0;
    }
    kcaps_emit_json(&c, stdout);
}

int main(int argc, char **argv)
{
    const char *in_path = NULL;
    const char *out_path = NULL;
    const char *report_path = NULL;
    struct kcap_list report;
    const char *glslc_bin = getenv("KUDACC_GLSLC");
    if (!glslc_bin || !glslc_bin[0]) glslc_bin = "glslc";

    memset(&report, 0, sizeof report);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--caps")) {
            emit_caps();
            return 0;
        } else if (!strcmp(argv[i], "-o") && i + 1 < argc) {
            out_path = argv[++i];
        } else if (!strcmp(argv[i], "--report") && i + 1 < argc) {
            report_path = argv[++i];
        } else if (!in_path) {
            in_path = argv[i];
        } else {
            fprintf(stderr, "Usage: kudacc-vk <input.kmeta> -o <output.kvk> "
                    "[--report <file>] [--caps]\n");
            return 1;
        }
    }
    if (!in_path || !out_path) {
        fprintf(stderr, "Usage: kudacc-vk <input.kmeta> -o <output.kvk> "
                "[--report <file>] [--caps]\n");
        return 1;
    }

    size_t sc_n = 0;
    uint8_t *sc = read_file(in_path, &sc_n);
    /* Fail-closed consumer gate: refuse any sidecar violating the kmeta
     * semantic contract (kmeta_contract.h C01..C15) before compiling it. */
    {
        struct kmeta_contract_report rep;
        if (kmeta_contract_check(sc, sc_n, &rep) != 0) {
            char det[256];
            kmeta_contract_format(&rep, det, sizeof det);
            fprintf(stderr, "kudacc-vk: kmeta contract violation: %s\n", det);
            free(sc);
            return 1;
        }
    }
    struct kmeta_header kh;
    memcpy(&kh, sc, sizeof kh);
    const size_t recs_end = sizeof(kh) + (size_t)kh.kernel_count * sizeof(struct kmeta_kernel);
    const char *glsl_base = (const char *)sc + recs_end;

    char tmpdir[] = "/tmp/kudacc-vk.XXXXXX";
    if (!mkdtemp(tmpdir)) {
        fprintf(stderr, "kudacc-vk: mkdtemp failed: %s\n", strerror(errno));
        return 1;
    }

    size_t alloc_n = kh.kernel_count ? kh.kernel_count : 1;
    struct vk_kuda_kernel *out_recs = (struct vk_kuda_kernel *)calloc(alloc_n, sizeof(*out_recs));
    uint8_t **spvs = (uint8_t **)calloc(alloc_n, sizeof(uint8_t *));
    size_t *spv_lens = (size_t *)calloc(alloc_n, sizeof(size_t));
    char (*comp_paths)[PATH_MAX] = (char (*)[PATH_MAX])calloc(alloc_n, sizeof(*comp_paths));
    char (*spv_paths)[PATH_MAX]  = (char (*)[PATH_MAX])calloc(alloc_n, sizeof(*spv_paths));
    if (!out_recs || !spvs || !spv_lens || !comp_paths || !spv_paths) return 1;

    /* Phase 1: rewrite every kernel's GLSL and stage .comp inputs */
    for (uint32_t i = 0; i < kh.kernel_count; i++) {
        struct kmeta_kernel kr;
        memcpy(&kr, sc + sizeof(kh) + (size_t)i * sizeof(kr), sizeof(kr));
        if (recs_end + kr.glsl_offset + kr.glsl_bytes > sc_n) {
            fprintf(stderr, "kudacc-vk: %s: glsl payload out of range\n", kr.name);
            return 1;
        }

        struct vk_kuda_kernel *vr = &out_recs[i];
        memcpy(vr->name, kr.name, sizeof vr->name);
        memcpy(vr->local_size, kr.local_size, sizeof vr->local_size);
        vr->shared_size   = kr.shared_size;
        vr->nparams       = kr.nparams;
        vr->pointer_count = kr.pointer_count;
        vr->scalar_count  = kr.scalar_count;
        vr->uses_shuffle  = kr.uses_shuffle;
        memcpy(vr->pointer_ordinals, kr.pointer_ordinals, sizeof vr->pointer_ordinals);
        memcpy(vr->params, kr.params, sizeof vr->params);

        char *vk_glsl = transform_glsl_to_vulkan(glsl_base + kr.glsl_offset, kr.glsl_bytes, vr);

        snprintf(comp_paths[i], sizeof comp_paths[i], "%s/%u_%s.comp", tmpdir, i, kr.name);
        snprintf(spv_paths[i], sizeof spv_paths[i], "%s/%u_%s.spv", tmpdir, i, kr.name);
        write_file(comp_paths[i], vk_glsl, strlen(vk_glsl));
        free(vk_glsl);
    }

    /* Phase 2: compile all .comp -> .spv concurrently (bounded by KUDACC_VK_JOBS) */
    if (compile_all_parallel(glslc_bin, out_recs, comp_paths, spv_paths, kh.kernel_count) != 0) {
        free(comp_paths);
        free(spv_paths);
        free(spvs);
        free(spv_lens);
        free(out_recs);
        free(sc);
        return 1;
    }

    /* Phase 3: read, validate, and pack SPIR-V payloads in deterministic index order */
    size_t payload_total = 0;
    for (uint32_t i = 0; i < kh.kernel_count; i++) {
        struct vk_kuda_kernel *vr = &out_recs[i];
        spvs[i] = read_file(spv_paths[i], &spv_lens[i]);
        unlink(spv_paths[i]);

        if ((spv_lens[i] & 3u) != 0 || spv_lens[i] < 20u) {
            fprintf(stderr, "kudacc-vk: invalid SPIR-V size %zu for '%s'\n", spv_lens[i], vr->name);
            return 1;
        }
        {
            uint32_t spv_magic = 0;
            memcpy(&spv_magic, spvs[i], sizeof spv_magic);
            if (spv_magic != VK_KUDA_SPV_MAGIC) {
                fprintf(stderr, "kudacc-vk: invalid SPIR-V magic 0x%08x for '%s'\n",
                        spv_magic, vr->name);
                return 1;
            }
        }
        vr->spv_offset = (uint32_t)payload_total;
        vr->spv_bytes  = (uint32_t)spv_lens[i];
        payload_total += spv_lens[i];
        if (kcap_list_add(&report, vr->name, KCAP_EMIT, -1, NULL) != 0) {
            fprintf(stderr, "kudacc-vk: out of memory recording report\n");
            return 1;
        }
    }
    rmdir(tmpdir);
    free(comp_paths);
    free(spv_paths);

    size_t hdr_and_recs = sizeof(struct vk_kuda_header) +
                          (size_t)kh.kernel_count * sizeof(struct vk_kuda_kernel);
    size_t total = hdr_and_recs + payload_total;
    uint8_t *img = (uint8_t *)calloc(1, total);
    if (!img) return 1;

    struct vk_kuda_header vh;
    memset(&vh, 0, sizeof vh);
    vh.magic        = VK_KUDA_MAGIC;
    vh.version      = VK_KUDA_VERSION;
    vh.header_bytes = (uint32_t)sizeof(vh);
    vh.kernel_count = kh.kernel_count;
    vh.total_bytes  = (uint32_t)total;

    memcpy(img, &vh, sizeof vh);
    memcpy(img + sizeof(vh), out_recs, (size_t)kh.kernel_count * sizeof(struct vk_kuda_kernel));
    for (uint32_t i = 0; i < kh.kernel_count; i++) {
        memcpy(img + hdr_and_recs + out_recs[i].spv_offset, spvs[i], spv_lens[i]);
        free(spvs[i]);
    }
    write_file(out_path, img, total);

    if (report_path && kcap_report_write(&report, report_path) != 0) {
        fprintf(stderr, "kudacc-vk: cannot write report %s\n", report_path);
        return 1;
    }
    kcap_list_free(&report);

    free(img);
    free(spvs);
    free(spv_lens);
    free(out_recs);
    free(sc);
    return 0;
}
