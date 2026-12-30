/*
 * kfe_parse.c - recursive-descent parser for the OpenCL-C subset.  It builds
 * the AST in clc.h, resolves every variable to a frame slot (or a file-scope
 * global), assigns typed byte offsets so pointer arithmetic works against real
 * host memory, folds constant initialisers for globals, and resolves calls to
 * either a user function or a builtin.  Constructs outside the subset produce a
 * diagnostic and a NULL program (-> CL_BUILD_PROGRAM_FAILURE).
 */
#include "kfe.h"
#include "kfe_lex.h"
#include "kfe_builtins.h"
#include "../kmeta.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdarg.h>
#include <ctype.h>

typedef struct {
    char       *name;
    int         is_float;
    long long   ival;
    double      fval;
} kfe_const;

typedef struct {
    kfe_lexer   *L;
    kfe_program *prog;
    kfe_function *curfn;
    int          frame_off;
    int          local_off;     /* __local static bump allocator            */
    int          sym_visible;   /* lookup high-water mark (<= nsyms)        */
    int          scope[64];
    int          nscope;
    struct { char *name; kfe_type type; } tdefs[64];
    int          ntdefs;
    kfe_const    consts[192];
    int          nconsts;
    char         err[1024];
    int          has_err;
    char         warn[4096];    /* skipped out-of-subset declarations       */
    /* ---- CUDA extensions ---- */
    int          extern_c_depth;   /* open extern "C" { } blocks            */
    int          pending_reqd_wg[3];/* __launch_bounds__ awaiting its kernel */
    int          has_pending_wg;
    struct { int line; int rows; int grid_stride; char param[32]; } pragmas[64]; /* pragma scan */
    int          npragmas;
    /* ---- function templates (constant integer parameters only) ---------- */
    struct {
        char *name;
        char *params[4];
        int   nparams;
        int   tok_start, tok_end;  /* definition span in L->toks            */
        kfe_token *toks;           /* owned copy: nested instantiation swaps L */
        int   ntoks;
    } tmpls[32];
    int ntmpls;
    struct {
        char *base;
        long long args[4];
        int   nargs;
        kfe_function *fn;
    } insts[64];
    int ninsts;
    int inst_depth;
    int in_targs;     /* parsing template arguments: '>' closes, not compares */
} Parser;

static int find_template(Parser *P, const char *name);
static kfe_function *instantiate_template(Parser *P, int ti,
                                          const long long *args, int nargs);
static int const_int(kfe_expr *e, long long *out);

/* ---- error / token helpers ---------------------------------------------- */
static void perr(Parser *P, const char *fmt, ...)
{
    va_list ap;
    if (P->has_err) return;
    P->has_err = 1;
    {
        int line = P->L->pos < P->L->ntoks ? P->L->toks[P->L->pos].line : 0;
        snprintf(P->err, sizeof(P->err), "%d: ", line);
    }
    {
        size_t n = strlen(P->err);
        va_start(ap, fmt);
        vsnprintf(P->err + n, sizeof(P->err) - n, fmt, ap);
        va_end(ap);
    }
}

static kfe_token *tk(Parser *P) { return &P->L->toks[P->L->pos]; }
static kfe_token *tkn(Parser *P, int k) {
    int i = P->L->pos + k;
    if (i >= P->L->ntoks) i = P->L->ntoks - 1;
    return &P->L->toks[i];
}
static void adv(Parser *P) { if (P->L->pos < P->L->ntoks - 1) P->L->pos++; }
static int  is_punct(Parser *P, int p) { return tk(P)->kind == TK_PUNCT && tk(P)->punct == p; }
static int  is_ident(Parser *P, const char *s) {
    return tk(P)->kind == TK_IDENT && !strcmp(tk(P)->text, s);
}
static int  peek_punct(Parser *P, int k, int p) {
    kfe_token *t = tkn(P, k);
    return t->kind == TK_PUNCT && t->punct == p;
}
static int eat_punct(Parser *P, int p) { if (is_punct(P, p)) { adv(P); return 1; } return 0; }
static int expect_punct(Parser *P, int p, const char *what) {
    if (!eat_punct(P, p)) { perr(P, "expected %s", what); return 0; }
    return 1;
}
static char *expect_ident(Parser *P, const char *what) {
    if (tk(P)->kind != TK_IDENT) { perr(P, "expected %s", what); return NULL; }
    {
        char *s = tk(P)->text;
        adv(P);
        return s;
    }
}
static char *dupstr(const char *s) { return s ? strdup(s) : NULL; }

/* non-fatal diagnostic: out-of-subset constructs are skipped with a warning
 * (mirrors clc's decline-with-reason; the rest of the TU still compiles) */
static void pwarn(Parser *P, const char *fmt, ...)
{
    va_list ap;
    size_t n = strlen(P->warn);
    int line = P->L->pos < P->L->ntoks ? P->L->toks[P->L->pos].line : 0;
    if (n + 64 >= sizeof(P->warn)) return;
    snprintf(P->warn + n, sizeof(P->warn) - n, "%d: ", line);
    n = strlen(P->warn);
    va_start(ap, fmt);
    vsnprintf(P->warn + n, sizeof(P->warn) - n, fmt, ap);
    va_end(ap);
    n = strlen(P->warn);
    if (n + 2 < sizeof(P->warn)) { P->warn[n] = '\n'; P->warn[n + 1] = 0; }
}

/* ---- name tables --------------------------------------------------------- */
static int scalar_from_name(const char *s, kfe_base *b)
{
    if (!strcmp(s,"char")||!strcmp(s,"int8_t"))    { *b=KFE_CHAR; return 1; }
    if (!strcmp(s,"uchar")||!strcmp(s,"uint8_t"))  { *b=KFE_UCHAR; return 1; }
    if (!strcmp(s,"short")||!strcmp(s,"int16_t"))  { *b=KFE_SHORT; return 1; }
    if (!strcmp(s,"ushort")||!strcmp(s,"uint16_t")){ *b=KFE_USHORT; return 1; }
    if (!strcmp(s,"int")||!strcmp(s,"int32_t"))    { *b=KFE_INT; return 1; }
    if (!strcmp(s,"uint")||!strcmp(s,"uint32_t"))  { *b=KFE_UINT; return 1; }
    if (!strcmp(s,"long")||!strcmp(s,"int64_t"))   { *b=KFE_LONG; return 1; }
    if (!strcmp(s,"ulong")||!strcmp(s,"uint64_t")) { *b=KFE_ULONG; return 1; }
    if (!strcmp(s,"float"))                        { *b=KFE_FLOAT; return 1; }
    if (!strcmp(s,"double"))                       { *b=KFE_DOUBLE; return 1; }
    if (!strcmp(s,"half"))                         { *b=KFE_HALF; return 1; }
    if (!strcmp(s,"bool"))                         { *b=KFE_BOOL; return 1; }
    if (!strcmp(s,"void"))                         { *b=KFE_VOID; return 1; }
    if (!strcmp(s,"size_t"))                       { *b=KFE_SIZE_T; return 1; }
    if (!strcmp(s,"ptrdiff_t"))                    { *b=KFE_PTRDIFF_T; return 1; }
    if (!strcmp(s,"intptr_t"))                     { *b=KFE_LONG; return 1; }
    if (!strcmp(s,"uintptr_t"))                    { *b=KFE_ULONG; return 1; }
    if (!strcmp(s,"sampler_t"))                    { *b=KFE_SAMPLER_T; return 1; }
    if (!strcmp(s,"image2d_t"))                    { *b=KFE_IMAGE2D_T; return 1; }
    if (!strcmp(s,"image3d_t"))                    { *b=KFE_IMAGE3D_T; return 1; }
    return 0;
}

/* match a (possibly vector) base type name; returns 1 and fills *b,*v */
static int match_base_name(const char *s, kfe_base *b, int *v)
{
    int len = (int)strlen(s);
    int digits = 0;
    while (digits < len && isdigit((unsigned char)s[len-1-digits])) digits++;
    if (digits > 0 && digits < len) {
        char pre[40];
        int vec;
        if (len - digits >= (int)sizeof(pre)) return 0;
        memcpy(pre, s, len - digits);
        pre[len - digits] = '\0';
        vec = atoi(s + (len - digits));
        if (vec != 2 && vec != 3 && vec != 4 && vec != 8 && vec != 16) return 0;
        if (!scalar_from_name(pre, b)) return 0;
        if (*b == KFE_VOID) return 0;
        *v = vec;
        return 1;
    }
    *v = 1;
    return scalar_from_name(s, b);
}

static int is_qualifier_ident(const char *s)
{
    static const char *q[] = {
        "__global","global","__local","local","__constant","constant",
        "__private","private","const","__const","restrict","__restrict",
        "volatile","__volatile","unsigned","signed","short","long","struct",
        "inline","__inline","static",
        /* CUDA storage / function qualifiers recognised as type prefixes */
        "__shared__","__constant__","__device__","__restrict__",
        "__forceinline__","__host__","extern","union","constexpr",NULL
    };
    int i;
    for (i = 0; q[i]; i++) if (!strcmp(s, q[i])) return 1;
    return 0;
}

static int lookup_typedef(Parser *P, const char *s, kfe_type *out)
{
    int i;
    for (i = 0; i < P->ntdefs; i++)
        if (!strcmp(P->tdefs[i].name, s)) { *out = P->tdefs[i].type; return 1; }
    return 0;
}

static int lookup_const(Parser *P, const char *s, kfe_const *out)
{
    int i;
    for (i = 0; i < P->nconsts; i++)
        if (!strcmp(P->consts[i].name, s)) { *out = P->consts[i]; return 1; }
    return 0;
}

static void add_const_int(Parser *P, const char *n, long long v)
{
    if (P->nconsts >= (int)(sizeof(P->consts)/sizeof(P->consts[0]))) return;
    P->consts[P->nconsts].name = dupstr(n);
    P->consts[P->nconsts].is_float = 0;
    P->consts[P->nconsts].ival = v;
    P->consts[P->nconsts].fval = (double)v;
    P->nconsts++;
}
static void add_const_flt(Parser *P, const char *n, double v)
{
    if (P->nconsts >= (int)(sizeof(P->consts)/sizeof(P->consts[0]))) return;
    P->consts[P->nconsts].name = dupstr(n);
    P->consts[P->nconsts].is_float = 1;
    P->consts[P->nconsts].ival = (long long)v;
    P->consts[P->nconsts].fval = v;
    P->nconsts++;
}

static kfe_struct *find_struct(Parser *P, const char *name);

/* does the current token begin a type specifier? */
static int is_type_start(Parser *P)
{
    kfe_token *t = tk(P);
    kfe_base b; int v;
    kfe_type td;
    if (t->kind != TK_IDENT) return 0;
    if (is_qualifier_ident(t->text)) return 1;
    if (lookup_typedef(P, t->text, &td)) return 1;
    if (match_base_name(t->text, &b, &v)) return 1;
    if (find_struct(P, t->text)) return 1;
    return 0;
}

/* ---- scope / symbol management ------------------------------------------ */
/* Symbol slots are bump-allocated and never reclaimed: AST nodes hold slot
 * indices, so closing a scope only hides the names (hidden flag), it does not
 * free the slots.  A sibling scope redeclaring a name gets a fresh slot. */
static void scope_enter(Parser *P) { P->scope[P->nscope++] = P->sym_visible; }
static void scope_leave(Parser *P)
{
    int mark = P->scope[--P->nscope], i;
    for (i = mark; i < P->curfn->nsyms; i++)
        P->curfn->syms[i].hidden = 1;
    P->sym_visible = mark;
}

static int find_symbol(Parser *P, const char *name)
{
    int i;
    for (i = P->sym_visible - 1; i >= 0; i--)
        if (!P->curfn->syms[i].hidden && P->curfn->syms[i].name &&
            !strcmp(P->curfn->syms[i].name, name))
            return i;
    return -1;
}

static int align_up(int v, int a) { return (v + a - 1) & ~(a - 1); }

static int add_symbol(Parser *P, const char *name, kfe_type type, int is_array,
                      int byte_size, int is_param)
{
    kfe_symbol *s;
    int idx, al, off;
    if (P->curfn->nsyms >= KFE_MAX_SYMS) { perr(P, "too many local symbols"); return -1; }
    idx = P->curfn->nsyms;
    s = &P->curfn->syms[idx];
    memset(s, 0, sizeof(*s));
    s->name = dupstr(name);
    s->type = type;
    s->is_array = is_array;
    s->is_param = is_param;
    s->param_index = is_param ? idx : -1;
    s->size = byte_size;
    al = kfe_type_align(&type);
    if (al < 1) al = 1;
    if (!is_param && !type.pointer && type.as == KFE_AS_LOCAL) {
        /* statically-declared __local object: lives in the work-group block */
        off = align_up(P->local_off, al);
        s->offset = off;
        P->local_off = off + byte_size;
    } else {
        off = align_up(P->frame_off, al);
        s->offset = off;
        P->frame_off = off + byte_size;
    }
    P->curfn->nsyms++;
    /* slots are bump-allocated and never reclaimed: after a scope_leave the
     * high-water mark can lag nsyms, so a plain ++ would leave the new symbol
     * outside the lookup range.  Closed names are excluded by ->hidden. */
    P->sym_visible = P->curfn->nsyms;
    return idx;
}

/* ---- struct parsing ------------------------------------------------------ */
static kfe_struct *register_struct(Parser *P, kfe_struct *s)
{
    kfe_struct **ns = (kfe_struct **)realloc(P->prog->structs,
                                             sizeof(kfe_struct *) * (P->prog->nstructs + 1));
    if (!ns) { perr(P, "out of memory"); return NULL; }
    P->prog->structs = ns;
    P->prog->structs[P->prog->nstructs++] = s;
    return s;
}

static kfe_struct *find_struct(Parser *P, const char *name)
{
    int i;
    if (!name) return NULL;
    for (i = 0; i < P->prog->nstructs; i++)
        if (P->prog->structs[i]->name && !strcmp(P->prog->structs[i]->name, name))
            return P->prog->structs[i];
    return NULL;
}

/* forward decls for mutual recursion */
static int  parse_type(Parser *P, kfe_type *out, int *is_const);
static kfe_expr *parse_expr(Parser *P);
static kfe_expr *parse_assignment(Parser *P);
static kfe_expr *parse_unary_expr(Parser *P);
static kfe_stmt *parse_statement(Parser *P);
static kfe_stmt *parse_block(Parser *P);
static void skip_balanced(Parser *P, int open, int close);
static void parse_launch_bounds(Parser *P);
static void parse_typedef(Parser *P);
static kfe_type kfe_builtin_result_type(Parser *P, int id, kfe_expr **args, int nargs);
static kfe_type kfe_decode_convert_type(const char *suffix);
static kfe_type kfe_decode_vload_type(Parser *P, const char *name, kfe_expr **args, int nargs);
static int  kfe_find_global(Parser *P, const char *name);
static int  add_string_global(Parser *P, const char *text);

/* parse "struct/union [Name] { ... }" body; returns the aggregate (registered).
 * For a union every field sits at offset 0 and the size is the largest field. */
static kfe_struct *parse_struct_def(Parser *P, char *name, int is_union)
{
    kfe_struct *s = (kfe_struct *)calloc(1, sizeof(*s));
    int off = 0, maxal = 1, maxsz = 0;
    if (!s) { perr(P, "out of memory"); return NULL; }
    s->name = name ? dupstr(name) : NULL;
    s->is_union = is_union;
    if (!expect_punct(P, P_LBRACE, "'{'")) { free(s); return NULL; }
    while (!P->has_err && !is_punct(P, P_RBRACE) && tk(P)->kind != TK_EOF) {
        kfe_type ft; int is_const = 0;
        if (!parse_type(P, &ft, &is_const)) { perr(P, "bad struct field type"); free(s); return NULL; }
        do {
            char *fn = expect_ident(P, "field name");
            int fsize, al, foff, flen = 0;
            if (!fn) { free(s); return NULL; }
            /* array field? */
            if (is_punct(P, P_LBRACK)) {
                adv(P);
                {
                    kfe_expr *sze = parse_assignment(P);
                    long long n = 0;
                    if (sze && const_int(sze, &n) && n > 0) {
                        flen = (int)n;
                        ft.pointer = 0;
                        fsize = kfe_type_size(&ft) * flen;
                    } else {
                        perr(P, "array field needs constant size");
                        fsize = kfe_type_size(&ft);
                    }
                }
                expect_punct(P, P_RBRACK, "']'");
            } else {
                fsize = kfe_type_size(&ft);
            }
            al = kfe_type_align(&ft);
            if (al < 1) al = 1;
            if (al > maxal) maxal = al;
            if (is_union) {
                foff = 0;
                if (fsize > maxsz) maxsz = fsize;
            } else {
                off = align_up(off, al);
                foff = off;
            }
            if (s->nfields >= KFE_MAX_FIELDS) { perr(P, "too many fields"); }
            else {
                s->fields[s->nfields].name = dupstr(fn);
                s->fields[s->nfields].type = ft;
                s->fields[s->nfields].offset = foff;
                s->fields[s->nfields].size = fsize;
                s->fields[s->nfields].array_len = flen;
                s->nfields++;
            }
            if (!is_union) off += fsize;
        } while (eat_punct(P, P_COMMA));
        if (!expect_punct(P, P_SEMI, "';' after field")) break;
    }
    expect_punct(P, P_RBRACE, "'}'");
    s->size = align_up(is_union ? maxsz : off, maxal);
    s->align = maxal;
    return register_struct(P, s);
}

/* ---- type parsing -------------------------------------------------------- */
/* A struct of exactly four same-base scalar fields named x,y,z,w is
 * layout-identical to the native vector type (CUDA's float4 is precisely
 * such a struct); lower it to vec=4 so loads/stores/field access reuse the
 * vector paths. */
static void vec_shape_struct(kfe_type *t)
{
    kfe_struct *s;
    int i;
    if (t->base != KFE_STRUCT || !t->str) return;
    s = t->str;
    if (s->is_union || s->nfields != 4) return;
    for (i = 0; i < 4; i++)
        if (s->fields[i].type.vec != 1 || s->fields[i].type.pointer ||
            s->fields[i].type.base != s->fields[0].type.base)
            return;
    if (strcmp(s->fields[0].name, "x") || strcmp(s->fields[1].name, "y") ||
        strcmp(s->fields[2].name, "z") || strcmp(s->fields[3].name, "w"))
        return;
    t->base = s->fields[0].type.base;
    t->vec = 4;
    t->str = NULL;
}

/* Returns 1 and fills *out if a type was parsed; 0 if the tokens do not begin
 * a type (peek position is unchanged in that case). */
static int parse_type(Parser *P, kfe_type *out, int *is_const)
{
    kfe_type t;
    kfe_as as = KFE_AS_PRIVATE;
    int cconst = 0, sign = 0, nlong = 0, nshort = 0, have_base = 0, vec = 1;
    kfe_base base = KFE_INT;
    kfe_struct *str = NULL;
    int guard = 0;

    memset(&t, 0, sizeof(t));
    if (is_const) *is_const = 0;

    /* consume leading qualifiers */
    while (guard++ < 16 && tk(P)->kind == TK_IDENT) {
        const char *s = tk(P)->text;
        if (!strcmp(s,"__global")||!strcmp(s,"global")) { as=KFE_AS_GLOBAL; adv(P); continue; }
        if (!strcmp(s,"__local")||!strcmp(s,"local"))   { as=KFE_AS_LOCAL; adv(P); continue; }
        if (!strcmp(s,"__constant")||!strcmp(s,"constant")) { as=KFE_AS_CONSTANT; adv(P); continue; }
        if (!strcmp(s,"__private")||!strcmp(s,"private")) { as=KFE_AS_PRIVATE; adv(P); continue; }
        /* CUDA storage-class qualifiers */
        if (!strcmp(s,"__shared__"))   { as=KFE_AS_LOCAL; adv(P); continue; }
        if (!strcmp(s,"__constant__")) { as=KFE_AS_CONSTANT; adv(P); continue; }
        if (!strcmp(s,"__device__")||!strcmp(s,"__forceinline__")||
            !strcmp(s,"__host__")||!strcmp(s,"extern")) { adv(P); continue; }
        if (!strcmp(s,"__restrict__")) { adv(P); continue; }
        if (!strcmp(s,"__align__")) { adv(P); skip_balanced(P, P_LPAREN, P_RPAREN); continue; }
        if (!strcmp(s,"const")||!strcmp(s,"__const")||!strcmp(s,"constexpr")) { cconst=1; adv(P); continue; }
        if (!strcmp(s,"restrict")||!strcmp(s,"__restrict")) { adv(P); continue; }
        if (!strcmp(s,"volatile")||!strcmp(s,"__volatile")) { adv(P); continue; }
        if (!strcmp(s,"inline")||!strcmp(s,"__inline")||!strcmp(s,"static")) { adv(P); continue; }
        if (!strcmp(s,"unsigned")) { sign=-1; adv(P); continue; }
        if (!strcmp(s,"signed"))   { sign=1; adv(P); continue; }
        if (!strcmp(s,"long"))     { nlong++; adv(P); continue; }
        if (!strcmp(s,"short"))    { nshort=1; adv(P); continue; }
        if (!strcmp(s,"struct") || !strcmp(s,"union")) {
            int is_union = !strcmp(s,"union");
            adv(P);
            {
                char *nm = (tk(P)->kind == TK_IDENT) ? tk(P)->text : NULL;
                if (nm) adv(P);
                if (is_punct(P, P_LBRACE)) {
                    str = parse_struct_def(P, nm, is_union);
                } else {
                    str = find_struct(P, nm);
                }
                if (!str) { perr(P, "unknown struct '%s'", nm ? nm : "?"); return 0; }
            }
            base = KFE_STRUCT; have_base = 1; vec = 1;
            break;
        }
        /* typedef name? */
        {
            kfe_type td;
            if (lookup_typedef(P, s, &td)) {
                adv(P);   /* consume the typedef name token */
                t = td;
                if (cconst) t.is_const = 1;
                if (is_const) *is_const = cconst;
                if (as != KFE_AS_PRIVATE) t.as = as;
                /* allow trailing '*' */
                while (is_punct(P, P_MUL)) {
                    adv(P);
                    t.pointer = 1;
                    t.as = as;
                    if (is_punct(P, P_MUL)) { perr(P, "multi-level pointers unsupported"); return 0; }
                }
                vec_shape_struct(&t);
                *out = t;
                return 1;
            }
        }
        /* base name? */
        {
            kfe_base b; int v;
            if (match_base_name(s, &b, &v)) { base=b; vec=v; have_base=1; adv(P); break; }
        }
        /* C++: a struct tag is a type name without the 'struct' keyword */
        {
            kfe_struct *st = find_struct(P, s);
            if (st) { str = st; base = KFE_STRUCT; have_base = 1; vec = 1; adv(P); break; }
        }
        break;
    }

    if (!have_base) {
        if (nshort)      { base = (sign<0)?KFE_USHORT:KFE_SHORT; vec=1; have_base=1; }
        else if (nlong)  { base = (sign<0)?KFE_ULONG:KFE_LONG;   vec=1; have_base=1; }
        else if (sign)   { base = (sign<0)?KFE_UINT:KFE_INT;     vec=1; have_base=1; }
        else return 0;
    } else if (base != KFE_STRUCT) {
        /* apply sign modifiers to the recognised base */
        if (sign < 0) {
            if (base==KFE_CHAR) base=KFE_UCHAR; else if (base==KFE_SHORT) base=KFE_USHORT;
            else if (base==KFE_INT) base=KFE_UINT; else if (base==KFE_LONG) base=KFE_ULONG;
        } else if (sign > 0) {
            if (base==KFE_UCHAR) base=KFE_CHAR; else if (base==KFE_USHORT) base=KFE_SHORT;
            else if (base==KFE_UINT) base=KFE_INT; else if (base==KFE_ULONG) base=KFE_LONG;
        }
    }

    t.base = base;
    t.vec = vec;
    t.pointer = 0;
    t.as = as;
    t.str = str;

    /* trailing pointer stars and qualifiers */
    for (;;) {
        if (is_punct(P, P_MUL)) {
            adv(P);
            if (t.pointer) { perr(P, "multi-level pointers unsupported"); return 0; }
            t.pointer = 1;
            t.as = as;
            continue;
        }
        if (tk(P)->kind == TK_IDENT &&
            (!strcmp(tk(P)->text,"const")||!strcmp(tk(P)->text,"restrict")||
             !strcmp(tk(P)->text,"__restrict")||!strcmp(tk(P)->text,"__restrict__")||
             !strcmp(tk(P)->text,"volatile")||!strcmp(tk(P)->text,"constexpr"))) {
            if (!strcmp(tk(P)->text,"const")||!strcmp(tk(P)->text,"constexpr")) cconst = 1;
            adv(P);
            continue;
        }
        if (tk(P)->kind == TK_IDENT &&
            (!strcmp(tk(P)->text,"__global")||!strcmp(tk(P)->text,"global")||
             !strcmp(tk(P)->text,"__local")||!strcmp(tk(P)->text,"local")||
             !strcmp(tk(P)->text,"__constant")||!strcmp(tk(P)->text,"constant"))) {
            const char *s = tk(P)->text;
            as = (!strcmp(s,"__global")||!strcmp(s,"global")) ? KFE_AS_GLOBAL :
                 (!strcmp(s,"__local")||!strcmp(s,"local")) ? KFE_AS_LOCAL : KFE_AS_CONSTANT;
            t.as = as;
            adv(P);
            continue;
        }
        break;
    }
    if (is_const) *is_const = cconst;
    t.is_const = cconst;
    vec_shape_struct(&t);
    *out = t;
    return 1;
}


/* ---- expression helpers -------------------------------------------------- */
static kfe_expr *new_expr(kfe_ekind k)
{
    kfe_expr *e = (kfe_expr *)calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->kind = k;
    e->field_index = -1;
    return e;
}

static kfe_type zero_type(void) { kfe_type t; memset(&t, 0, sizeof(t)); return t; }

static kfe_type mk_scalar(kfe_base b)
{
    kfe_type t = zero_type();
    t.base = b; t.vec = 1;
    return t;
}

static int int_rank(kfe_base b)
{
    switch (b) {
    case KFE_BOOL:   return 1;
    case KFE_CHAR: case KFE_UCHAR: return 2;
    case KFE_SHORT: case KFE_USHORT: return 3;
    case KFE_INT: case KFE_UINT: return 4;
    case KFE_LONG: case KFE_ULONG: return 5;
    default: return 0;
    }
}

static kfe_type promote(kfe_type t)
{
    if (!t.pointer && !kfe_type_is_float(&t) && t.vec == 1) {
        if (t.base==KFE_BOOL||t.base==KFE_CHAR||t.base==KFE_UCHAR||
            t.base==KFE_SHORT||t.base==KFE_USHORT)
            t.base = KFE_INT;
    }
    return t;
}

static int is_unsigned_base(kfe_base b)
{
    return b==KFE_UCHAR||b==KFE_USHORT||b==KFE_UINT||b==KFE_ULONG||b==KFE_BOOL;
}

/* usual arithmetic conversions for two operand types */
static kfe_type bin_result(kfe_type a, kfe_type b)
{
    kfe_type r;
    int vec = a.vec > b.vec ? a.vec : b.vec;
    if (a.pointer) return a;
    if (b.pointer) return b;
    memset(&r, 0, sizeof(r));
    r.vec = vec;
    if (kfe_type_is_float(&a) || kfe_type_is_float(&b)) {
        r.base = (a.base==KFE_DOUBLE||b.base==KFE_DOUBLE) ? KFE_DOUBLE : KFE_FLOAT;
        return r;
    }
    a = promote(a); b = promote(b);
    {
        int ra = int_rank(a.base), rb = int_rank(b.base);
        int au = is_unsigned_base(a.base), bu = is_unsigned_base(b.base);
        if (ra == rb) {
            r.base = (au||bu) ? (ra>=5?KFE_ULONG:KFE_UINT) : (ra>=5?KFE_LONG:KFE_INT);
        } else {
            kfe_base hi = ra>rb ? a.base : b.base;
            int hiu   = ra>rb ? au : bu;
            int hirank= ra>rb ? ra : rb;
            int lorank= ra>rb ? rb : ra;
            if (hiu)               r.base = hi;
            else if (hirank>lorank)r.base = hi;
            else                   r.base = (hirank>=5)?KFE_ULONG:KFE_UINT;
        }
    }
    return r;
}

static kfe_expr *mk_binop(Parser *P, kfe_op op, kfe_expr *a, kfe_expr *b)
{
    kfe_expr *e = new_expr(E_BINOP);
    if (!e) { perr(P, "out of memory"); return NULL; }
    e->op = op;
    e->a = a; e->b = b;
    if (op==OP_EQ||op==OP_NE||op==OP_LT||op==OP_LE||op==OP_GT||op==OP_GE||
        op==OP_LAND||op==OP_LOR) {
        int av = a ? a->type.vec : 1, bv = b ? b->type.vec : 1;
        kfe_type r = mk_scalar(KFE_INT);
        r.vec = (av > bv) ? av : bv;   /* scalar <op> vector -> intN mask */
        if ((op==OP_LAND||op==OP_LOR)) r.vec = 1;
        e->type = r;
    } else if (op==OP_SHL||op==OP_SHR) {
        /* C: the shift result type is the promoted left operand (the right
         * operand only supplies the count); keeping it signed preserves the
         * arithmetic-vs-logical right-shift distinction. */
        e->type = promote(a?a->type:zero_type());
    } else {
        e->type = bin_result(a?a->type:zero_type(), b?b->type:zero_type());
    }
    return e;
}

/* ---- primary / postfix / unary ------------------------------------------ */
static kfe_expr *parse_postfix(Parser *P, kfe_expr *base);

static int parse_swizzle_components(const char *s, char *out, int *n)
{
    int i, len = (int)strlen(s);
    if (len < 1 || len > 4) return 0;
    for (i = 0; i < len; i++) {
        char c = s[i];
        int idx = -1;
        if (c=='x'||c=='r'||c=='s') idx = 0;
        else if (c=='y'||c=='g'||c=='t') idx = 1;
        else if (c=='z'||c=='b'||c=='p') idx = 2;
        else if (c=='w'||c=='a'||c=='q') idx = 3;
        else return 0;
        /* sN form handled separately */
        out[i] = (char)idx;
    }
    *n = len;
    return 1;
}

static int parse_swizzle_hex(const char *s, char *out, int *n)
{
    /* sN / sNM... where N in 0..f */
    int i, len = (int)strlen(s);
    if (len < 2 || s[0] != 's') return 0;
    len -= 1;
    if (len < 1 || len > 4) return 0;
    for (i = 0; i < len; i++) {
        char c = (char)tolower((unsigned char)s[1+i]);
        int v = isdigit((unsigned char)c) ? (c-'0') : (c-'a'+10);
        if (v < 0 || v > 15) return 0;
        out[i] = (char)v;
    }
    *n = len;
    return 1;
}

static kfe_expr *parse_primary(Parser *P)
{
    kfe_token *t = tk(P);

    if (t->kind == TK_INT) {
        kfe_expr *e = new_expr(E_CONST_INT);
        e->li = t->ival;
        e->type = mk_scalar(t->is_long ? (t->is_unsigned?KFE_ULONG:KFE_LONG)
                                       : (t->is_unsigned?KFE_UINT:KFE_INT));
        if (!t->is_unsigned && !t->is_long && t->ival <= 2147483647LL)
            e->type = mk_scalar(KFE_INT);
        e->ld = (double)t->ival;
        adv(P);
        return e;
    }
    if (t->kind == TK_FLOAT) {
        kfe_expr *e = new_expr(E_CONST_FLOAT);
        e->ld = t->fval;
        e->li = (long long)t->fval;
        e->type = mk_scalar(KFE_FLOAT);
        adv(P);
        return e;
    }
    if (t->kind == TK_STRING) {
        /* string literal -> a file-scope char[] constant; yields char* */
        int gi = add_string_global(P, t->text);
        kfe_expr *e;
        adv(P);
        if (gi < 0) return NULL;
        e = new_expr(E_VAR);
        e->is_global = 1;
        e->gindex = gi;
        e->type = P->prog->globals[gi].type;
        e->type.pointer = 1;
        e->type.as = KFE_AS_CONSTANT;
        return parse_postfix(P, e);
    }
    if (is_punct(P, P_LPAREN)) {
        /* could be a parenthesised expr, a cast, or a compound literal */
        kfe_type ty; int is_const = 0;
        int save = P->L->pos;
        adv(P); /* consume '(' */
        if (is_type_start(P) && parse_type(P, &ty, &is_const)) {
            /* we parsed a type: cast or compound literal */
            if (is_punct(P, P_LBRACE)) {
                kfe_expr *e = new_expr(E_COMPOUND);
                adv(P);
                e->type = ty;
                if (!is_punct(P, P_RBRACE)) {
                    for (;;) {
                        kfe_expr *v = parse_assignment(P);
                        if (!v) return NULL;
                        if (e->ninit < KFE_MAX_VEC) e->init[e->ninit++] = v;
                        if (!eat_punct(P, P_COMMA)) break;
                    }
                }
                expect_punct(P, P_RBRACE, "'}'");
                return parse_postfix(P, e);
            }
            expect_punct(P, P_RPAREN, "')'");
            if (ty.vec > 1 && is_punct(P, P_LPAREN)) {
                /* vector constructor: (float4)(a,b,c,d) */
                kfe_expr *e = new_expr(E_COMPOUND);
                e->type = ty;
                adv(P);
                if (!is_punct(P, P_RPAREN)) {
                    for (;;) {
                        kfe_expr *v = parse_assignment(P);
                        if (!v) return NULL;
                        if (e->ninit < KFE_MAX_VEC) e->init[e->ninit++] = v;
                        if (!eat_punct(P, P_COMMA)) break;
                    }
                }
                expect_punct(P, P_RPAREN, "')'");
                return parse_postfix(P, e);
            }
            {
                kfe_expr *operand = parse_unary_expr(P);
                kfe_expr *e;
                if (!operand) return NULL;
                e = new_expr(E_CAST);
                e->type = ty;
                e->a = operand;
                return parse_postfix(P, e);
            }
        }
        /* plain parenthesised expression */
        P->L->pos = save;
        adv(P); /* '(' */
        {
            kfe_expr *e = parse_expr(P);
            if (!e) return NULL;
            expect_punct(P, P_RPAREN, "')'");
            return parse_postfix(P, e);
        }
    }
    if (t->kind == TK_IDENT) {
        const char *name = t->text;
        /* C++ named casts: static_cast<T>(x), reinterpret_cast<T*>(x), ... */
        if (!strcmp(name,"static_cast") || !strcmp(name,"reinterpret_cast") ||
            !strcmp(name,"const_cast")) {
            kfe_type ty; int is_const = 0;
            adv(P);
            if (!eat_punct(P, P_LT)) { perr(P, "expected '<' after %s", name); return NULL; }
            if (!parse_type(P, &ty, &is_const)) { perr(P, "bad cast type"); return NULL; }
            if (!eat_punct(P, P_GT)) { perr(P, "expected '>' in cast"); return NULL; }
            if (!expect_punct(P, P_LPAREN, "'('")) return NULL;
            {
                kfe_expr *operand = parse_assignment(P);
                kfe_expr *e;
                if (!operand) return NULL;
                expect_punct(P, P_RPAREN, "')'");
                e = new_expr(E_CAST);
                e->type = ty;
                e->a = operand;
                return parse_postfix(P, e);
            }
        }
        /* C++ functional cast: float(x), int(x), uint(x), size_t(x), ... */
        {
            kfe_base fb; int fv = 1;
            if (match_base_name(name, &fb, &fv) && peek_punct(P, 1, P_LPAREN)) {
                kfe_expr *operand, *e;
                kfe_type ty = mk_scalar(fb);
                ty.vec = fv;
                adv(P); adv(P); /* name '(' */
                operand = parse_assignment(P);
                if (!operand) return NULL;
                expect_punct(P, P_RPAREN, "')'");
                e = new_expr(E_CAST);
                e->type = ty;
                e->a = operand;
                return parse_postfix(P, e);
            }
        }
        /* boolean / null constants */
        if (!strcmp(name,"true"))  { kfe_expr*e=new_expr(E_CONST_INT); e->li=1; e->ld=1; e->type=mk_scalar(KFE_BOOL); adv(P); return e; }
        if (!strcmp(name,"false")) { kfe_expr*e=new_expr(E_CONST_INT); e->li=0; e->ld=0; e->type=mk_scalar(KFE_BOOL); adv(P); return e; }
        if (!strcmp(name,"NULL") || !strcmp(name,"nullptr")) { kfe_expr*e=new_expr(E_CONST_INT); e->li=0; e->ld=0; e->type=mk_scalar(KFE_LONG); e->type.pointer=1; adv(P); return e; }
        {
            kfe_const c;
            if (lookup_const(P, name, &c)) {
                kfe_expr *e;
                if (c.is_float) { e=new_expr(E_CONST_FLOAT); e->ld=c.fval; e->li=(long long)c.fval; e->type=mk_scalar(KFE_FLOAT); }
                else { e=new_expr(E_CONST_INT); e->li=c.ival; e->ld=(double)c.ival; e->type=mk_scalar(KFE_INT); }
                adv(P);
                return e;
            }
        }
        /* CUDA built-in vector variables (all uint3) */
        {
            int cv = KFE_CVAR_NONE;
            if (!strcmp(name,"threadIdx"))      cv = KFE_CVAR_THREAD_IDX;
            else if (!strcmp(name,"blockIdx"))  cv = KFE_CVAR_BLOCK_IDX;
            else if (!strcmp(name,"blockDim"))  cv = KFE_CVAR_BLOCK_DIM;
            else if (!strcmp(name,"gridDim"))   cv = KFE_CVAR_GRID_DIM;
            if (cv != KFE_CVAR_NONE) {
                kfe_expr *e = new_expr(E_VAR);
                e->cuda_builtin = cv;
                e->type = mk_scalar(KFE_UINT); e->type.vec = 3;
                adv(P);
                return parse_postfix(P, e);
            }
        }
        adv(P);
        /* function template instantiation: name<const, ...>(args) */
        {
            kfe_function *tmpl_fn = NULL;
            if (is_punct(P, P_LT)) {
                int ti = find_template(P, name);
                if (ti >= 0) {
                    long long ta[4]; int nt = 0;
                    adv(P); /* '<' */
                    P->in_targs++;
                    for (;;) {
                        kfe_expr *ce = parse_assignment(P);
                        long long v;
                        if (!ce || !const_int(ce, &v)) {
                            perr(P, "template argument must be a constant integer");
                            break;
                        }
                        if (nt < 4) ta[nt++] = v;
                        if (!eat_punct(P, P_COMMA)) break;
                    }
                    P->in_targs--;
                    if (!P->has_err) {
                        expect_punct(P, P_GT, "'>'");
                        tmpl_fn = instantiate_template(P, ti, ta, nt);
                    }
                }
            }
        /* CUDA device-side launch <<<grid, block>>>: the lexer splits it into
         * '<<' '<', so it never reaches the call path.  Diagnose it here. */
        if (is_punct(P, P_SHL) && tkn(P,1)->kind == TK_PUNCT &&
            tkn(P,1)->punct == P_LT) {
            perr(P, "dynamic parallelism not implemented (dynamic_parallelism)");
            return NULL;
        }
        /* function/builtin call? */
        if (is_punct(P, P_LPAREN)) {
            kfe_expr *e = new_expr(E_CALL);
            e->name = dupstr(name);
            e->type = mk_scalar(KFE_INT); /* refined below / by fixup */
            adv(P); /* '(' */
            if (!is_punct(P, P_RPAREN)) {
                for (;;) {
                    kfe_expr *a = parse_assignment(P);
                    if (!a) return NULL;
                    if (e->nargs < KFE_MAX_ARGS) e->args[e->nargs++] = a;
                    else perr(P, "too many call arguments");
                    if (!eat_punct(P, P_COMMA)) break;
                }
            }
            expect_punct(P, P_RPAREN, "')'");
            /* CUDA device-side launch <<<grid, block>>>: dynamic parallelism is
             * out of scope this period.  Hard-diagnose with the capability it
             * needs rather than letting the kernel drop as a parse warning. */
            if (is_punct(P, P_SHL) && tkn(P,1)->kind == TK_PUNCT &&
                tkn(P,1)->punct == P_LT) {
                perr(P, "dynamic parallelism not implemented (dynamic_parallelism)");
                return NULL;
            }
            /* resolve builtin vs user function */
            if (tmpl_fn) {
                e->callee = tmpl_fn;
                e->type = tmpl_fn->ret;
            } else {
                int id = kfe_builtin_lookup(name);
                if (id != BI_NONE) {
                    e->is_builtin = 1;
                    e->builtin_id = id;
                    e->type = kfe_builtin_result_type(P, id, e->args, e->nargs);
                } else if (!strncmp(name, "convert_", 8)) {
                    e->is_builtin = 1; e->builtin_id = BI_CONVERT;
                    e->type = kfe_decode_convert_type(name + 8);
                } else if (!strncmp(name, "as_", 3)) {
                    e->is_builtin = 1; e->builtin_id = BI_AS;
                    e->type = kfe_decode_convert_type(name + 3);
                } else if (!strncmp(name, "vload", 5)) {
                    e->is_builtin = 1; e->builtin_id = BI_VLOAD;
                    e->type = kfe_decode_vload_type(P, name, e->args, e->nargs);
                } else if (!strncmp(name, "vstore", 6)) {
                    e->is_builtin = 1; e->builtin_id = BI_VSTORE;
                    e->type = mk_scalar(KFE_VOID);
                } else if (!strcmp(name, "printf")) {
                    e->is_builtin = 1; e->builtin_id = BI_PRINTF;
                    e->type = mk_scalar(KFE_INT);
                } else if (!strncmp(name, "make_", 5)) {
                    /* make_float4 / make_int2 / make_uint3 ... constructors */
                    kfe_base b; int v;
                    if (match_base_name(name + 5, &b, &v) && b != KFE_VOID) {
                        e->is_builtin = 1; e->builtin_id = BI_MAKE_VEC;
                        e->type = mk_scalar(b); e->type.vec = v;
                    } else {
                        kfe_function *f = kfe_program_find_func(P->prog, name);
                        if (f) { e->callee = f; e->type = f->ret; }
                    }
                } else {
                    kfe_function *f = kfe_program_find_func(P->prog, name);
                    if (f) { e->callee = f; e->type = f->ret; }
                    /* else: resolved in the fixup pass (forward reference) */
                }
            }
            return parse_postfix(P, e);
        }
        }
        /* variable reference */
        {
            int si = find_symbol(P, name);
            kfe_expr *e = new_expr(E_VAR);
            if (si >= 0) {
                e->sym = si;
                e->type = P->curfn->syms[si].type;
                if (P->curfn->syms[si].is_array) {
                    /* array decays to a pointer to its storage; keep the
                     * address space so a __shared__ array stays shared (the
                     * code generator routes it to GLSL `shared` storage). */
                    e->type = P->curfn->syms[si].type;
                    e->type.pointer = 1;
                }
            } else {
                int gi = kfe_find_global(P, name);
                if (gi >= 0) {
                    e->is_global = 1;
                    e->gindex = gi;
                    e->type = P->prog->globals[gi].type;
                    if (P->prog->globals[gi].is_array) {
                        e->type.pointer = 1;
                    }
                } else {
                    perr(P, "undeclared identifier '%s'", name);
                    return NULL;
                }
            }
            return parse_postfix(P, e);
        }
    }
    perr(P, "unexpected token in expression");
    return NULL;
}

static kfe_expr *parse_postfix(Parser *P, kfe_expr *base)
{
    for (;;) {
        if (is_punct(P, P_LBRACK)) {
            kfe_expr *idx, *e;
            adv(P);
            idx = parse_expr(P);
            expect_punct(P, P_RBRACK, "']'");
            /* 2D local array: fold a[i][j] into a[i*dim1 + j] */
            if (base->kind == E_VAR && base->sym >= 0 && P->curfn &&
                P->curfn->syms[base->sym].array_dim1 > 0) {
                int dim1 = P->curfn->syms[base->sym].array_dim1;
                kfe_expr *col, *k, *mul, *add;
                if (!is_punct(P, P_LBRACK)) { perr(P, "2D array requires two indices"); return NULL; }
                adv(P);
                col = parse_expr(P);
                expect_punct(P, P_RBRACK, "']'");
                k = new_expr(E_CONST_INT); k->li = dim1; k->ld = (double)dim1;
                k->type = mk_scalar(KFE_INT);
                mul = new_expr(E_BINOP); mul->op = OP_MUL; mul->a = idx; mul->b = k;
                mul->type = idx->type;
                add = new_expr(E_BINOP); add->op = OP_ADD; add->a = mul; add->b = col;
                add->type = idx->type;
                idx = add;
            }
            e = new_expr(E_INDEX);
            e->a = base; e->b = idx;
            /* result type = pointee type */
            if (base->type.pointer) {
                e->type = base->type; e->type.pointer = 0;
            } else if (base->type.base == KFE_STRUCT) {
                e->type = base->type; /* struct array element */
            } else {
                e->type = base->type; /* array of scalar: element type */
            }
            base = e;
            continue;
        }
        if (is_punct(P, P_DOT) || is_punct(P, P_ARROW)) {
            int arrow = is_punct(P, P_ARROW);
            char *fld;
            adv(P);
            fld = expect_ident(P, "field/component name");
            if (!fld) return NULL;
            if (arrow) {
                kfe_expr *d = new_expr(E_UNOP);
                d->op = OP_DEREF; d->a = base;
                d->type = base->type; d->type.pointer = 0;
                base = d;
            }
            if (base->type.base == KFE_STRUCT && base->type.str) {
                kfe_expr *e = new_expr(E_FIELD);
                int i;
                e->a = base; e->name = dupstr(fld);
                e->field_index = -1;
                for (i = 0; i < base->type.str->nfields; i++)
                    if (!strcmp(base->type.str->fields[i].name, fld)) { e->field_index = i; break; }
                if (e->field_index < 0) { perr(P, "no such field '%s'", fld); return NULL; }
                e->type = base->type.str->fields[i].type;
                if (base->type.str->fields[i].array_len > 0) {
                    e->array_len = base->type.str->fields[i].array_len;
                    e->type.pointer = 1;   /* array decays to pointer */
                }
                base = e;
                continue;
            }
            /* vector swizzle / component */
            {
                kfe_expr *e = new_expr(E_SWIZZLE);
                char comps[4]; int n = 0;
                e->a = base;
                if (parse_swizzle_hex(fld, comps, &n) || parse_swizzle_components(fld, comps, &n)) {
                    int i;
                    for (i = 0; i < n; i++) e->swizzle[i] = comps[i];
                    e->nswiz = n;
                    e->type = base->type;
                    e->type.vec = n;
                    if (n == 1) e->type.vec = 1;
                } else {
                    perr(P, "bad swizzle '%s'", fld);
                    return NULL;
                }
                base = e;
                continue;
            }
        }
        if (is_punct(P, P_INC) || is_punct(P, P_DEC)) {
            kfe_expr *e = new_expr(E_POSTOP);
            e->op = is_punct(P, P_INC) ? OP_POST_INC : OP_POST_DEC;
            e->a = base;
            e->type = base->type;
            adv(P);
            base = e;
            continue;
        }
        break;
    }
    return base;
}

static kfe_expr *parse_unary_expr(Parser *P)
{
    if (is_punct(P, P_SUB) || is_punct(P, P_ADD) || is_punct(P, P_NOT) ||
        is_punct(P, P_BNOT) || is_punct(P, P_MUL) || is_punct(P, P_AND) ||
        is_punct(P, P_INC) || is_punct(P, P_DEC)) {
        int p = tk(P)->punct;
        kfe_expr *operand, *e;
        adv(P);
        operand = parse_unary_expr(P);
        if (!operand) return NULL;
        if (p == P_ADD) return operand; /* unary + is a no-op */
        e = new_expr(E_UNOP);
        switch (p) {
        case P_SUB: e->op = OP_NEG;  e->type = operand->type; break;
        case P_NOT: e->op = OP_LNOT; e->type = mk_scalar(KFE_INT); e->type.vec = operand->type.vec>1?operand->type.vec:1; break;
        case P_BNOT: e->op = OP_BNOT; e->type = operand->type; break;
        case P_MUL: e->op = OP_DEREF; e->type = operand->type; e->type.pointer = 0; break;
        case P_AND: e->op = OP_ADDR;
                    e->type = operand->type;
                    if (!e->type.pointer) e->type.pointer = 1;
                    break;
        case P_INC: e->op = OP_PRE_INC; e->type = operand->type; break;
        case P_DEC: e->op = OP_PRE_DEC; e->type = operand->type; break;
        }
        e->a = operand;
        return e;
    }
    {
        kfe_expr *base = parse_primary(P);
        if (!base) return NULL;
        return base; /* parse_primary already ran postfix for idents */
    }
}

static kfe_expr *parse_mul(Parser *P)
{
    kfe_expr *a = parse_unary_expr(P);
    while (a && (is_punct(P,P_MUL)||is_punct(P,P_DIV)||is_punct(P,P_MOD))) {
        kfe_op op = is_punct(P,P_MUL)?OP_MUL:(is_punct(P,P_DIV)?OP_DIV:OP_MOD);
        kfe_expr *b; adv(P);
        b = parse_unary_expr(P);
        if (!b) return NULL;
        a = mk_binop(P, op, a, b);
    }
    return a;
}
static kfe_expr *parse_add(Parser *P)
{
    kfe_expr *a = parse_mul(P);
    while (a && (is_punct(P,P_ADD)||is_punct(P,P_SUB))) {
        kfe_op op = is_punct(P,P_ADD)?OP_ADD:OP_SUB;
        kfe_expr *b; adv(P);
        b = parse_mul(P);
        if (!b) return NULL;
        a = mk_binop(P, op, a, b);
    }
    return a;
}
static kfe_expr *parse_shift(Parser *P)
{
    kfe_expr *a = parse_add(P);
    while (a && (is_punct(P,P_SHL)||is_punct(P,P_SHR))) {
        kfe_op op = is_punct(P,P_SHL)?OP_SHL:OP_SHR;
        kfe_expr *b; adv(P);
        b = parse_add(P);
        if (!b) return NULL;
        a = mk_binop(P, op, a, b);
        if (a) a->type = promote(a->a->type), a->type.pointer=0;
    }
    return a;
}
static kfe_expr *parse_rel(Parser *P)
{
    kfe_expr *a = parse_shift(P);
    while (a && (is_punct(P,P_LT)||(is_punct(P,P_GT)&&!P->in_targs)||is_punct(P,P_LE)||is_punct(P,P_GE))) {
        kfe_op op = is_punct(P,P_LT)?OP_LT:(is_punct(P,P_GT)?OP_GT:(is_punct(P,P_LE)?OP_LE:OP_GE));
        kfe_expr *b; adv(P);
        b = parse_shift(P);
        if (!b) return NULL;
        a = mk_binop(P, op, a, b);
    }
    return a;
}
static kfe_expr *parse_eq(Parser *P)
{
    kfe_expr *a = parse_rel(P);
    while (a && (is_punct(P,P_EQ)||is_punct(P,P_NE))) {
        kfe_op op = is_punct(P,P_EQ)?OP_EQ:OP_NE;
        kfe_expr *b; adv(P);
        b = parse_rel(P);
        if (!b) return NULL;
        a = mk_binop(P, op, a, b);
    }
    return a;
}
static kfe_expr *parse_bitand(Parser *P)
{
    kfe_expr *a = parse_eq(P);
    while (a && is_punct(P,P_AND)) { kfe_expr*b; adv(P); b=parse_eq(P); if(!b)return NULL; a=mk_binop(P,OP_BAND,a,b); }
    return a;
}
static kfe_expr *parse_bitxor(Parser *P)
{
    kfe_expr *a = parse_bitand(P);
    while (a && is_punct(P,P_XOR)) { kfe_expr*b; adv(P); b=parse_bitand(P); if(!b)return NULL; a=mk_binop(P,OP_BXOR,a,b); }
    return a;
}
static kfe_expr *parse_bitor(Parser *P)
{
    kfe_expr *a = parse_bitxor(P);
    while (a && is_punct(P,P_OR)) { kfe_expr*b; adv(P); b=parse_bitxor(P); if(!b)return NULL; a=mk_binop(P,OP_BOR,a,b); }
    return a;
}
static kfe_expr *parse_land(Parser *P)
{
    kfe_expr *a = parse_bitor(P);
    while (a && is_punct(P,P_LAND)) { kfe_expr*b; adv(P); b=parse_bitor(P); if(!b)return NULL; a=mk_binop(P,OP_LAND,a,b); }
    return a;
}
static kfe_expr *parse_lor(Parser *P)
{
    kfe_expr *a = parse_land(P);
    while (a && is_punct(P,P_LOR)) { kfe_expr*b; adv(P); b=parse_land(P); if(!b)return NULL; a=mk_binop(P,OP_LOR,a,b); }
    return a;
}

static kfe_expr *parse_ternary(Parser *P)
{
    kfe_expr *c = parse_lor(P);
    if (c && is_punct(P, P_QUESTION)) {
        kfe_expr *e, *a, *b;
        adv(P);
        a = parse_expr(P);
        expect_punct(P, P_COLON, "':'");
        b = parse_ternary(P);
        if (!a || !b) return NULL;
        e = new_expr(E_TERNARY);
        e->a = c; e->b = a; e->c = b;
        e->type = bin_result(a->type, b->type);
        return e;
    }
    return c;
}

static int assign_op_from_punct(int p, kfe_op *op)
{
    switch (p) {
    case P_ASSIGN:   *op = OP_ASSIGN; return 1;
    case P_ADD_ASG:  *op = OP_ADD_ASG; return 1;
    case P_SUB_ASG:  *op = OP_SUB_ASG; return 1;
    case P_MUL_ASG:  *op = OP_MUL_ASG; return 1;
    case P_DIV_ASG:  *op = OP_DIV_ASG; return 1;
    case P_MOD_ASG:  *op = OP_MOD_ASG; return 1;
    case P_AND_ASG:  *op = OP_BAND_ASG; return 1;
    case P_OR_ASG:   *op = OP_BOR_ASG; return 1;
    case P_XOR_ASG:  *op = OP_BXOR_ASG; return 1;
    case P_SHL_ASG:  *op = OP_SHL_ASG; return 1;
    case P_SHR_ASG:  *op = OP_SHR_ASG; return 1;
    default: return 0;
    }
}

static kfe_expr *parse_assignment(Parser *P)
{
    kfe_expr *lhs = parse_ternary(P);
    if (lhs && tk(P)->kind == TK_PUNCT) {
        kfe_op op;
        if (assign_op_from_punct(tk(P)->punct, &op)) {
            kfe_expr *rhs, *e;
            adv(P);
            rhs = parse_assignment(P);
            if (!rhs) return NULL;
            e = new_expr(E_ASSIGN);
            e->op = op;
            e->a = lhs; e->b = rhs;
            e->type = lhs->type;
            return e;
        }
    }
    return lhs;
}

static kfe_expr *parse_expr(Parser *P)
{
    return parse_assignment(P);
}


/* ---- builtin result-type helpers ---------------------------------------- */
static kfe_type kfe_decode_convert_type(const char *suffix)
{
    char buf[64];
    kfe_base b; int v;
    char *us;
    snprintf(buf, sizeof(buf), "%s", suffix);
    /* strip rounding mode and _sat suffix */
    if ((us = strstr(buf, "_sat"))) *us = '\0';
    if ((us = strstr(buf, "_rtz"))) *us = '\0';
    if ((us = strstr(buf, "_rte"))) *us = '\0';
    if ((us = strstr(buf, "_rtp"))) *us = '\0';
    if ((us = strstr(buf, "_rtn"))) *us = '\0';
    if (match_base_name(buf, &b, &v)) {
        kfe_type t = zero_type();
        t.base = b; t.vec = v;
        return t;
    }
    {
        kfe_type t = zero_type();
        t.base = KFE_INT; t.vec = 1;
        return t;
    }
}

static int trailing_int(const char *s)
{
    int len = (int)strlen(s), d = 0, i, v = 0, mul = 1;
    while (d < len && isdigit((unsigned char)s[len-1-d])) d++;
    if (!d) return 1;
    for (i = len - d; i < len; i++) { v = v * 10 + (s[i]-'0'); }
    (void)mul;
    return v;
}

static kfe_type kfe_decode_vload_type(Parser *P, const char *name, kfe_expr **args, int nargs)
{
    kfe_type t = zero_type();
    int vec = trailing_int(name + 5);
    t.vec = vec;
    t.base = KFE_INT;
    if (strstr(name, "half")) {
        t.base = KFE_FLOAT;
    } else if (nargs >= 2 && args[1]) {
        kfe_type pt = args[1]->type;
        t.base = pt.base;
        if (pt.base == KFE_VOID) t.base = KFE_INT;
    }
    (void)P;
    return t;
}

static kfe_type kfe_builtin_result_type(Parser *P, int id, kfe_expr **args, int nargs)
{
    kfe_type a0 = (nargs > 0 && args[0]) ? args[0]->type : mk_scalar(KFE_INT);
    kfe_type r;
    (void)P;
    switch (id) {
    /* scalar reductions */
    case BI_DOT: case BI_LENGTH: case BI_DISTANCE: case BI_FAST_LENGTH:
    case BI_FAST_DISTANCE:
        r = a0; r.vec = 1; return r;
    /* predicates -> scalar int */
    case BI_ANY: case BI_ALL:
        return mk_scalar(KFE_INT);
    /* per-lane relational -> intN */
    case BI_ISEQUAL: case BI_ISNOTEQUAL: case BI_ISGREATER: case BI_ISGREATEREQUAL:
    case BI_ISLESS: case BI_ISLESSEQUAL: case BI_ISLESSGREATER: case BI_ISFINITE:
    case BI_ISINF: case BI_ISNAN: case BI_ISNORMAL: case BI_ISORDERED:
    case BI_ISUNORDERED: case BI_SIGNBIT:
        r = mk_scalar(KFE_INT); r.vec = a0.vec; return r;
    /* work-item ids -> size_t scalar */
    case BI_GET_GLOBAL_ID: case BI_GET_GLOBAL_SIZE: case BI_GET_GLOBAL_OFFSET:
    case BI_GET_LOCAL_ID: case BI_GET_LOCAL_SIZE: case BI_GET_GROUP_ID:
    case BI_GET_NUM_GROUPS:
        return mk_scalar(KFE_SIZE_T);
    case BI_GET_WORK_DIM:
        return mk_scalar(KFE_INT);
    case BI_BARRIER: case BI_VSTORE:
        return mk_scalar(KFE_VOID);
    /* select/bitselect -> the value arg type */
    case BI_SELECT: case BI_BITSELECT:
        return (nargs > 0 && args[0]) ? args[0]->type : a0;
    /* ---- CUDA intrinsics ---- */
    case BI_SYNCWARP:
        return mk_scalar(KFE_VOID);
        /* result is the old value: same scalar type as the value argument */
        return (nargs > 1 && args[1]) ? args[1]->type : mk_scalar(KFE_INT);
    case BI_F2I_RN:
        return mk_scalar(KFE_INT);
    case BI_BYTE_PERM:
        return mk_scalar(KFE_UINT);
    case BI_DP4A:
        return (nargs > 2 && args[2] && args[2]->type.base == KFE_UINT)
               ? mk_scalar(KFE_UINT) : mk_scalar(KFE_INT);
    case BI_H2F: case BI_FDIV: case BI_FRCP:
    case BI_FADD_RN: case BI_FSUB_RN: case BI_FMUL_RN:
        r = mk_scalar(KFE_FLOAT); r.vec = a0.vec; return r;
    case BI_F2H: case BI_USHORT_AS_HALF:
        r = mk_scalar(KFE_HALF); r.vec = a0.vec; return r;
    case BI_HALF_AS_USHORT:
        r = mk_scalar(KFE_USHORT); r.vec = a0.vec; return r;
    case BI_SHFL: case BI_SHFL_XOR: case BI_SHFL_DOWN: case BI_SHFL_UP:
        /* result type follows the shuffled value (args[1]), not the mask */
        return (nargs > 1 && args[1]) ? args[1]->type : a0;
    case BI_MAKE_VEC:
        return a0;  /* concrete vector type already set at the call site */
    case BI_ATOMIC_ADD:
    case BI_ATOMIC_SUB:
    case BI_ATOMIC_EXCH:
    case BI_ATOMIC_MIN:
    case BI_ATOMIC_MAX:
    case BI_ATOMIC_AND:
    case BI_ATOMIC_OR:
    case BI_ATOMIC_XOR:
    case BI_ATOMIC_CAS:
        r = a0; r.pointer = 0; r.is_const = 0; return r;
    case BI_BALLOT_SYNC:
    case BI_ACTIVEMASK:
    case BI_FLOAT_AS_UINT:
    case BI_BREV:
        return mk_scalar(KFE_UINT);
    case BI_ANY_SYNC:
    case BI_ALL_SYNC:
    case BI_FLOAT_AS_INT:
    case BI_FFS:
    case BI_POPCLL:
    case BI_CLZLL:
        return mk_scalar(KFE_INT);
    case BI_INT_AS_FLOAT:
    case BI_UINT_AS_FLOAT:
    case BI_LOW2FLOAT:
    case BI_HIGH2FLOAT:
        return mk_scalar(KFE_FLOAT);
    case BI_LOW2HALF:
    case BI_HIGH2HALF:
    case BI_HADD:
    case BI_HSUB:
    case BI_HMUL:
    case BI_HFMA:
        return mk_scalar(KFE_HALF);
    case BI_HALVES2HALF2:
    case BI_FLOAT22HALF2:
    case BI_FLOAT2HALF2:
    case BI_HADD2:
    case BI_HSUB2:
    case BI_HMUL2:
    case BI_HFMA2:
    case BI_HNEG2:
        r = mk_scalar(KFE_HALF); r.vec = 2; return r;
    case BI_HALF22FLOAT2:
        r = mk_scalar(KFE_FLOAT); r.vec = 2; return r;
    /* everything else: result shape follows the widest argument.  OpenCL-C
     * broadcasts scalar operands against vector ones, so a mixed call such as
     * fma(float, float4, float4) yields float4 -- not the first arg's scalar
     * type.  When args[0] is already the widest this returns args[0] unchanged,
     * so all-scalar and first-arg-is-vector calls behave exactly as before. */
    default: {
        int i;
        r = a0;
        for (i = 1; i < nargs; i++)
            if (args[i] && args[i]->type.vec > r.vec)
                r = args[i]->type;
        return r;
    }
    }
}

/* ---- file-scope globals -------------------------------------------------- */
static int kfe_find_global(Parser *P, const char *name)
{
    int i;
    for (i = 0; i < P->prog->nglobals; i++)
        if (!strcmp(P->prog->globals[i].name, name))
            return i;
    return -1;
}

/* Add a file-scope char[] holding a string literal; returns its global index. */
static int add_string_global(Parser *P, const char *text)
{
    kfe_global *ng;
    kfe_type t;
    int idx, len = (int)strlen(text) + 1;
    char nm[32];
    ng = (kfe_global *)realloc(P->prog->globals, sizeof(kfe_global) * (P->prog->nglobals + 1));
    if (!ng) { perr(P, "out of memory"); return -1; }
    P->prog->globals = ng;
    idx = P->prog->nglobals++;
    memset(&t, 0, sizeof(t));
    t.base = KFE_CHAR; t.vec = 1; t.as = KFE_AS_CONSTANT;
    snprintf(nm, sizeof(nm), "__str%d", idx);
    memset(&P->prog->globals[idx], 0, sizeof(kfe_global));
    P->prog->globals[idx].name = dupstr(nm);
    P->prog->globals[idx].type = t;
    P->prog->globals[idx].size = len;
    P->prog->globals[idx].is_array = 1;
    P->prog->globals[idx].data = calloc(1, len);
    memcpy(P->prog->globals[idx].data, text, len);
    return idx;
}

static int const_int(kfe_expr *e, long long *out)
{
    if (!e) return 0;
    if (e->kind == E_CONST_INT) { *out = e->li; return 1; }
    if (e->kind == E_CONST_FLOAT) { *out = (long long)e->ld; return 1; }
    if (e->kind == E_UNOP && e->op == OP_NEG) { long long v; if (const_int(e->a,&v)){*out=-v;return 1;} }
    if (e->kind == E_BINOP) {
        long long a, b;
        if (!const_int(e->a, &a) || !const_int(e->b, &b)) return 0;
        switch (e->op) {
        case OP_ADD:  *out = a + b;  return 1;
        case OP_SUB:  *out = a - b;  return 1;
        case OP_MUL:  *out = a * b;  return 1;
        case OP_DIV:  if (!b) return 0; *out = a / b; return 1;
        case OP_MOD:  if (!b) return 0; *out = a % b; return 1;
        case OP_SHL:  *out = a << b; return 1;
        case OP_SHR:  *out = a >> b; return 1;
        case OP_BAND: *out = a & b;  return 1;
        case OP_BOR:  *out = a | b;  return 1;
        case OP_BXOR: *out = a ^ b;  return 1;
        default: return 0;
        }
    }
    return 0;
}
static int const_flt(kfe_expr *e, double *out)
{
    if (!e) return 0;
    if (e->kind == E_CONST_FLOAT) { *out = e->ld; return 1; }
    if (e->kind == E_CONST_INT) { *out = (double)e->li; return 1; }
    if (e->kind == E_UNOP && e->op == OP_NEG) { double v; if (const_flt(e->a,&v)){*out=-v;return 1;} }
    return 0;
}

static void store_const_scalar(void *dst, kfe_type t, kfe_expr *e)
{
    double dv; long long iv;
    int gotf = const_flt(e, &dv);
    int goti = const_int(e, &iv);
    if (kfe_type_is_float(&t)) {
        double v = gotf ? dv : 0.0;
        if (t.base == KFE_FLOAT) { float f = (float)v; memcpy(dst,&f,4); }
        else { memcpy(dst,&v,8); }
    } else {
        long long v = goti ? iv : (long long)(gotf?dv:0);
        switch (kfe_type_size(&t)) {
        case 1: { signed char c=(signed char)v; memcpy(dst,&c,1); break; }
        case 2: { short s=(short)v; memcpy(dst,&s,2); break; }
        case 4: { int i=(int)v; memcpy(dst,&i,4); break; }
        default: { memcpy(dst,&v,8); break; }
        }
    }
}

static void fill_global(Parser *P, kfe_global *g, kfe_expr *init)
{
    if (!init) return;
    if (init->kind == E_COMPOUND) {
        int i, esz = kfe_type_size(&g->type);
        for (i = 0; i < init->ninit && i*esz < g->size; i++)
            store_const_scalar((char*)g->data + i*esz, g->type, init->init[i]);
    } else {
        store_const_scalar(g->data, g->type, init);
    }
    (void)P;
}

static int add_global(Parser *P, const char *name, kfe_type t, int is_array,
                      int byte_size, kfe_expr *init)
{
    kfe_global *ng;
    int idx;
    if (P->prog->nglobals >= KFE_MAX_GLOBALS) { perr(P, "too many globals"); return -1; }
    ng = (kfe_global *)realloc(P->prog->globals, sizeof(kfe_global) * (P->prog->nglobals + 1));
    if (!ng) { perr(P, "out of memory"); return -1; }
    P->prog->globals = ng;
    idx = P->prog->nglobals++;
    memset(&P->prog->globals[idx], 0, sizeof(kfe_global));
    P->prog->globals[idx].name = dupstr(name);
    P->prog->globals[idx].type = t;
    P->prog->globals[idx].size = byte_size;
    P->prog->globals[idx].is_array = is_array;
    P->prog->globals[idx].data = calloc(1, byte_size > 0 ? byte_size : 1);
    fill_global(P, &P->prog->globals[idx], init);
    return idx;
}

/* ---- statements ---------------------------------------------------------- */
static kfe_stmt *new_stmt(kfe_skind k)
{
    kfe_stmt *s = (kfe_stmt *)calloc(1, sizeof(*s));
    if (s) s->kind = k;
    return s;
}

static void block_add(kfe_stmt *block, kfe_stmt *s)
{
    kfe_stmt **nb;
    int cap = block->nbody ? (block->nbody * 2) : 8;
    nb = (kfe_stmt **)realloc(block->body, sizeof(kfe_stmt *) * cap);
    if (!nb) return;
    block->body = nb;
    block->body[block->nbody++] = s;
}

static kfe_stmt *parse_local_decl(Parser *P, kfe_type base, int is_const)
{
    kfe_stmt *decls[64];
    int count = 0;
    /* parse_type greedily ate the first declarator's '*' into base; hand it
     * back to the first declarator so siblings start from the plain base. */
    int base_ptr = base.pointer, first = 1;
    base.pointer = 0;
    (void)is_const;
    for (;;) {
        kfe_type t = base;
        char *name;
        int is_array = 0, alen = 0, dim1 = 0, is_extern_sh = 0, elem, bytesz, sym;
        kfe_stmt *s;
        if (first) { t.pointer = base_ptr; first = 0; }
        while (is_punct(P, P_MUL)) {
            adv(P);
            if (t.pointer) { perr(P, "multi-level pointers unsupported"); return NULL; }
            t.pointer = 1;
        }
        name = expect_ident(P, "variable name");
        if (!name) return NULL;
        if (eat_punct(P, P_LBRACK)) {
            is_array = 1;
            if (t.as == KFE_AS_LOCAL && is_punct(P, P_RBRACK)) {
                /* Dynamic shared memory: extern __shared__ T name[]; */
                adv(P);
                is_extern_sh = 1;
                alen = 0;
            } else {
                kfe_expr *sze; long long v;
                sze = parse_assignment(P);
                if (sze && const_int(sze, &v) && v > 0 && v <= 65536) alen = (int)v;
                else { perr(P, "array size must be a positive constant"); return NULL; }
                expect_punct(P, P_RBRACK, "']'");
                if (eat_punct(P, P_LBRACK)) {
                    /* 2D array: flatten to alen*dim1; indexing folds i*dim1+j */
                    kfe_expr *sze2; long long v2;
                    sze2 = parse_assignment(P);
                    if (sze2 && const_int(sze2, &v2) && v2 > 0 && v2 <= 65536) {
                        dim1 = (int)v2; alen *= dim1;
                    } else { perr(P, "array size must be a positive constant"); return NULL; }
                    expect_punct(P, P_RBRACK, "']'");
                }
            }
        }
        elem = kfe_type_size(&t);
        if (elem <= 0) elem = 1;
        bytesz = is_extern_sh ? 0 : (is_array ? elem * alen : elem);
        sym = add_symbol(P, name, t, is_array, bytesz, 0);
        if (sym < 0) return NULL;
        P->curfn->syms[sym].array_dim1 = dim1;
        P->curfn->syms[sym].is_extern_shared = is_extern_sh;
        s = new_stmt(S_DECL);
        s->type = t; s->name = dupstr(name); s->sym = sym;
        s->is_array = is_array; s->array_len = alen;
        s->is_extern_shared = is_extern_sh;
        if (eat_punct(P, P_ASSIGN)) {
            if (is_punct(P, P_LBRACE)) {
                kfe_expr *e = new_expr(E_COMPOUND);
                e->type = t;
                adv(P);
                if (!is_punct(P, P_RBRACE)) {
                    for (;;) {
                        kfe_expr *v = parse_assignment(P);
                        if (!v) return NULL;
                        if (e->ninit < KFE_MAX_VEC) e->init[e->ninit++] = v;
                        if (!eat_punct(P, P_COMMA)) break;
                    }
                }
                expect_punct(P, P_RBRACE, "'}'");
                s->init = e;
            } else {
                s->init = parse_assignment(P);
            }
        }
        if (is_const && !t.pointer && !is_array && s->init) {
            long long cv;
            if (const_int(s->init, &cv)) add_const_int(P, name, cv);
            else if (s->init->kind == E_CONST_FLOAT) add_const_flt(P, name, s->init->ld);
        }
        if (count < 64) decls[count++] = s;
        if (eat_punct(P, P_COMMA)) continue;
        break;
    }
    expect_punct(P, P_SEMI, "';'");
    if (count == 1) return decls[0];
    {
        kfe_stmt *b = new_stmt(S_BLOCK);
        int i;
        for (i = 0; i < count; i++) block_add(b, decls[i]);
        return b;
    }
}

static kfe_stmt *parse_block(Parser *P)
{
    kfe_stmt *b = new_stmt(S_BLOCK);
    scope_enter(P);
    expect_punct(P, P_LBRACE, "'{'");
    while (!P->has_err && !is_punct(P, P_RBRACE) && tk(P)->kind != TK_EOF) {
        kfe_stmt *s = parse_statement(P);
        if (!s) { if (!P->has_err) perr(P, "bad statement"); break; }
        block_add(b, s);
    }
    expect_punct(P, P_RBRACE, "'}'");
    scope_leave(P);
    return b;
}

static kfe_expr *dup_expr(kfe_expr *e)
{
    kfe_expr *n;
    int i;
    if (!e) return NULL;
    n = (kfe_expr *)calloc(1, sizeof(*n));
    if (!n) return NULL;
    *n = *e;
    n->a = dup_expr(e->a);
    n->b = dup_expr(e->b);
    n->c = dup_expr(e->c);
    n->name = e->name ? dupstr(e->name) : NULL;
    for (i = 0; i < e->nargs; i++) n->args[i] = dup_expr(e->args[i]);
    for (i = 0; i < e->ninit; i++) n->init[i] = dup_expr(e->init[i]);
    return n;
}

static kfe_stmt *parse_statement(Parser *P)
{
    if (P->has_err) return NULL;
    if (is_punct(P, P_LBRACE)) return parse_block(P);
    if (is_punct(P, P_SEMI)) { adv(P); return new_stmt(S_EXPR); }

    if (tk(P)->kind == TK_IDENT) {
        const char *w = tk(P)->text;
        if (!strcmp(w,"return")) {
            kfe_stmt *s = new_stmt(S_RETURN); adv(P);
            if (!is_punct(P,P_SEMI)) s->expr = parse_expr(P);
            expect_punct(P,P_SEMI,"';'");
            return s;
        }
        /* Inline PTX.  Only the sub-byte tensor-core MMA the quantised GEMV
         * kernels use is supported; it is desugared into a call to the
         * __intrinsic_imma GLSL builtin (4 outputs, 7 inputs) which the GA10B
         * backend lowers to IMMA.  Anything else is a hard error, not ignored. */
        if (!strcmp(w,"asm") || !strcmp(w,"__asm__")) {
            adv(P);
            if (tk(P)->kind==TK_IDENT &&
                (!strcmp(tk(P)->text,"volatile") || !strcmp(tk(P)->text,"__volatile__")))
                adv(P);
            if (!expect_punct(P,P_LPAREN,"'('")) return NULL;
            if (tk(P)->kind != TK_STRING) { perr(P,"asm template must be a string literal"); return NULL; }
            int mma_variant = -1;   /* 0: 16864 u4/s4  1: 16832 u8/s8  2: 16832 s8/s8 */
            if (strstr(tk(P)->text,"mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32"))
                mma_variant = 0;
            else if (strstr(tk(P)->text,"mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32"))
                mma_variant = 1;
            else if (strstr(tk(P)->text,"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"))
                mma_variant = 2;
            else if (strstr(tk(P)->text,"mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"))
                mma_variant = 3;
            if (mma_variant < 0) {
                perr(P,"unsupported inline asm (mma.sync m16n8k64 u4/s4, m16n8k32 u8/s8 s8/s8 or mxf4nvf4)");
                return NULL;
            }
            adv(P);
            kfe_expr *outs[4]; int nout = 0;
            kfe_expr *ins[16]; int nin = 0;
            for (int sect = 0; sect < 2; sect++) {
                if (!is_punct(P,P_COLON)) break;
                adv(P);
                if (is_punct(P,P_COLON) || is_punct(P,P_RPAREN)) continue;
                for (;;) {
                    if (tk(P)->kind != TK_STRING) { perr(P,"asm operand needs a constraint string"); return NULL; }
                    int is_out = (tk(P)->text[0]=='='); adv(P);
                    if (!expect_punct(P,P_LPAREN,"'('")) return NULL;
                    kfe_expr *oe = parse_expr(P);
                    if (!expect_punct(P,P_RPAREN,"')'")) return NULL;
                    if (!oe) return NULL;
                    if (is_out) {
                        if (sect != 0 || nout >= 4) { perr(P,"bad asm output operand"); return NULL; }
                        outs[nout++] = oe;
                    } else {
                        if (sect != 1 || nin >= 16) { perr(P,"bad asm input operand"); return NULL; }
                        ins[nin++] = oe;
                    }
                    if (!is_punct(P,P_COMMA)) break;
                    adv(P);
                }
            }
            if (!expect_punct(P,P_RPAREN,"')'")) return NULL;
            expect_punct(P,P_SEMI,"';'");
            if (nout != 4) { perr(P,"mma asm needs 4 outputs"); return NULL; }
            /* the s8/s8 form names only 4 inputs and repeats the zero register
             * for the remaining A/B/C slots: expand to the full 7. */
            kfe_expr *full[12];
            int nfull = 0;
            if (mma_variant == 3) {
                if (nin != 16) {
                    perr(P,"mxf4nvf4 mma asm needs 16 inputs");
                    return NULL;
                }
                /* A0..3, B0..1, C0..3, sfa, bidA, tidA, sfb, bidB, tidB:
                 * the bid/tid immediates ride the UR operand and stay 0. */
                for (int i = 0; i < 10; i++) full[i] = ins[i];
                full[10] = ins[10];
                full[11] = ins[13];
                nfull = 12;
            } else {
                if (mma_variant == 2 && nin == 4) {
                    full[0]=ins[0]; full[1]=ins[1]; full[2]=ins[3]; full[3]=dup_expr(ins[3]);
                    full[4]=ins[2]; full[5]=dup_expr(ins[3]); full[6]=dup_expr(ins[3]);
                } else if (nin == 7) {
                    for (int i = 0; i < 7; i++) full[i] = ins[i];
                } else { perr(P,"mma asm needs 7 inputs (or 4 for the s8/s8 form)"); return NULL; }
                nfull = 7;
            }
            kfe_expr *call = new_expr(E_CALL);
            call->name = dupstr(mma_variant == 3 ? "__intrinsic_omma" :
                                mma_variant ? "__intrinsic_imma8" : "__intrinsic_imma");
            call->is_builtin = 1;
            call->builtin_id = mma_variant == 3 ? BI_OMMA :
                               mma_variant ? BI_IMMA8 : BI_IMMA;
            for (int i = 0; i < 4; i++) call->args[i] = outs[i];
            for (int i = 0; i < nfull; i++) call->args[4+i] = full[i];
            call->nargs = 4 + nfull;
            if (mma_variant == 1 || mma_variant == 2) {
                kfe_expr *ve = new_expr(E_CONST_INT);
                ve->li = mma_variant;   /* 1 = u8/s8, 2 = s8/s8 */
                ve->type = outs[0]->type;
                call->args[4 + nfull] = ve;
                call->nargs = 5 + nfull;
            }
            call->type = outs[0]->type;
            kfe_stmt *st = new_stmt(S_EXPR);
            st->expr = call;
            return st;
        }
        if (!strcmp(w,"break"))    { adv(P); expect_punct(P,P_SEMI,"';'"); return new_stmt(S_BREAK); }
        if (!strcmp(w,"continue")) { adv(P); expect_punct(P,P_SEMI,"';'"); return new_stmt(S_CONTINUE); }
        if (!strcmp(w,"if")) {
            kfe_stmt *s = new_stmt(S_IF); adv(P);
            expect_punct(P,P_LPAREN,"'('");
            s->cond = parse_expr(P);
            expect_punct(P,P_RPAREN,"')'");
            s->thenb = parse_statement(P);
            if (tk(P)->kind==TK_IDENT && !strcmp(tk(P)->text,"else")) { adv(P); s->elseb = parse_statement(P); }
            return s;
        }
        if (!strcmp(w,"while")) {
            kfe_stmt *s = new_stmt(S_WHILE); adv(P);
            expect_punct(P,P_LPAREN,"'('");
            s->cond = parse_expr(P);
            expect_punct(P,P_RPAREN,"')'");
            s->thenb = parse_statement(P);
            return s;
        }
        if (!strcmp(w,"do")) {
            kfe_stmt *s = new_stmt(S_DOWHILE); adv(P);
            s->thenb = parse_statement(P);
            if (!(tk(P)->kind==TK_IDENT && !strcmp(tk(P)->text,"while"))) { perr(P,"expected 'while'"); return s; }
            adv(P);
            expect_punct(P,P_LPAREN,"'('");
            s->cond = parse_expr(P);
            expect_punct(P,P_RPAREN,"')'");
            expect_punct(P,P_SEMI,"';'");
            return s;
        }
        if (!strcmp(w,"for")) {
            kfe_stmt *s = new_stmt(S_FOR); adv(P);
            expect_punct(P,P_LPAREN,"'('");
            if (is_punct(P,P_SEMI)) { adv(P); }
            else if (is_type_start(P)) {
                kfe_type t; int c=0;
                if (!parse_type(P,&t,&c)) { perr(P,"bad for-init type"); return NULL; }
                s->sinit = parse_local_decl(P,t,c);
            } else {
                s->sinit = new_stmt(S_EXPR);
                s->sinit->expr = parse_expr(P);
                expect_punct(P,P_SEMI,"';'");
            }
            if (!is_punct(P,P_SEMI)) s->scond = parse_expr(P);
            expect_punct(P,P_SEMI,"';'");
            if (!is_punct(P,P_RPAREN)) s->sinc = parse_expr(P);
            expect_punct(P,P_RPAREN,"')'");
            s->sbody = parse_statement(P);
            return s;
        }
        if (!strcmp(w,"switch")) {
            kfe_stmt *s = new_stmt(S_SWITCH); adv(P);
            expect_punct(P,P_LPAREN,"'('");
            s->cond = parse_expr(P);
            expect_punct(P,P_RPAREN,"')'");
            s->thenb = parse_statement(P);
            return s;
        }
        if (!strcmp(w,"case")) {
            kfe_stmt *s = new_stmt(S_CASE); adv(P);
            s->expr = parse_expr(P);
            expect_punct(P,P_COLON,"':'");
            return s;
        }
        if (!strcmp(w,"default")) {
            kfe_stmt *s = new_stmt(S_DEFAULT); adv(P);
            expect_punct(P,P_COLON,"':'");
            return s;
        }
        if (!strcmp(w,"typedef")) {
            /* local typedef: registers the name, no runtime effect */
            parse_typedef(P);
            return new_stmt(S_EXPR);
        }
    }

    if (is_type_start(P)) {
        kfe_type t; int c=0;
        if (!parse_type(P,&t,&c)) {
            perr(P,"bad declaration"); return NULL;
        }
        return parse_local_decl(P,t,c);
    }
    {
        kfe_stmt *s = new_stmt(S_EXPR);
        s->expr = parse_expr(P);
        expect_punct(P,P_SEMI,"';'");
        return s;
    }
}

/* ---- attributes / helpers ----------------------------------------------- */
static void skip_balanced(Parser *P, int open, int close)
{
    int depth = 0;
    if (!is_punct(P, open)) return;
    for (;;) {
        if (is_punct(P, open)) depth++;
        else if (is_punct(P, close)) { depth--; if (depth==0){ adv(P); return; } }
        else if (tk(P)->kind==TK_EOF) return;
        adv(P);
    }
}

/* skip one top-level declaration: to ';' at brace depth 0, or through the
 * matching '}' of its body.  A '}' at depth 0 is left for the main loop (it
 * may close an extern "C" block).  Always advances at least one token. */
static void skip_declaration(Parser *P)
{
    int depth = 0, start = P->L->pos;
    while (tk(P)->kind != TK_EOF) {
        if (is_punct(P, P_LBRACE)) depth++;
        else if (is_punct(P, P_RBRACE)) {
            if (depth == 0) break;
            depth--;
            if (depth == 0) { adv(P); break; }
        } else if (is_punct(P, P_SEMI) && depth == 0) { adv(P); break; }
        adv(P);
    }
    if (P->L->pos == start && tk(P)->kind != TK_EOF) adv(P);
}

static void free_function(kfe_function *f);

/* recover from a failed top-level declaration: warn, drop any partially
 * registered functions, reset per-function parser state, skip the rest of
 * the declaration and keep parsing the TU.  When the declaration carried a
 * __global__ kernel, record its name and the diagnostic so the driver can
 * account for the loss instead of silently shrinking the kernel set. */
static void recover_top(Parser *P, int nfuncs_before, int decl_start)
{
    int start = decl_start, end, i;
    char reason[512];
    snprintf(reason, sizeof reason, "%s", P->err);
    pwarn(P, "skipping out-of-subset declaration: %s", P->err);
    while (P->prog->nfuncs > nfuncs_before)
        free_function(P->prog->funcs[--P->prog->nfuncs]);
    P->curfn = NULL;
    P->nscope = 0;
    P->sym_visible = 0;
    P->frame_off = 0;
    P->local_off = 0;
    P->has_pending_wg = 0;
    P->has_err = 0;
    P->err[0] = 0;
    skip_declaration(P);
    end = P->L->pos;

    /* find "__global__ [void] [__launch_bounds__(...)] <name>" in the span */
    for (i = start; i < end; i++) {
        kfe_token *t = &P->L->toks[i];
        int j = i + 1;
        if (t->kind != TK_IDENT || strcmp(t->text, "__global__")) continue;
        while (j < end && P->L->toks[j].kind == TK_IDENT &&
               !strcmp(P->L->toks[j].text, "void")) j++;
        while (j < end && P->L->toks[j].kind == TK_IDENT &&
               (!strcmp(P->L->toks[j].text, "__launch_bounds__") ||
                !strcmp(P->L->toks[j].text, "__attribute__"))) {
            int depth = 0;
            j++;
            while (j < end) {
                kfe_token *q = &P->L->toks[j];
                if (q->kind == TK_PUNCT && q->punct == P_LPAREN) depth++;
                else if (q->kind == TK_PUNCT && q->punct == P_RPAREN) {
                    depth--;
                    if (depth == 0) { j++; break; }
                }
                j++;
            }
        }
        if (j < end && P->L->toks[j].kind == TK_IDENT) {
            kfe_dropped *nd = (kfe_dropped *)realloc(
                P->prog->dropped,
                (size_t)(P->prog->ndropped + 1) * sizeof(*nd));
            if (!nd) return;
            P->prog->dropped = nd;
            nd[P->prog->ndropped].name = strdup(P->L->toks[j].text);
            nd[P->prog->ndropped].reason = strdup(reason);
            P->prog->ndropped++;
        }
        break;
    }
}

static int capture_reqd_wg(Parser *P, kfe_function *f)
{
    /* __attribute__((reqd_work_group_size(x,y,z))) - best effort capture */
    (void)P; (void)f;
    return 0;
}

static void skip_attributes(Parser *P, kfe_function *f)
{
    for (;;) {
        if (is_ident(P,"__attribute__") || is_ident(P,"__attribute")) {
            adv(P);
            capture_reqd_wg(P, f);
            skip_balanced(P, P_LPAREN, P_RPAREN);
            continue;
        }
        if (is_ident(P,"__launch_bounds__")) { parse_launch_bounds(P); continue; }
        break;
    }
}

static void add_function(kfe_program *prog, kfe_function *f)
{
    kfe_function **nf = (kfe_function **)realloc(prog->funcs, sizeof(kfe_function*)*(prog->nfuncs+1));
    if (!nf) return;
    prog->funcs = nf;
    prog->funcs[prog->nfuncs++] = f;
}

/* parse parameter list + body of a function whose return type and name are
 * already known (the '(' has NOT been consumed). */
static kfe_function *parse_function_rest(Parser *P, int is_kernel, int is_device,
                                         kfe_type ret, char *name)
{
    kfe_function *f = (kfe_function *)calloc(1, sizeof(*f));
    if (!f) { perr(P, "out of memory"); return NULL; }
    f->name = dupstr(name);
    f->is_kernel = is_kernel;
    f->is_device = is_device;
    f->start_line = tk(P)->line;
    f->ret = ret;
    add_function(P->prog, f);   /* register before body: allows recursion */

    P->curfn = f;
    P->frame_off = 0;
    P->local_off = 0;
    P->sym_visible = 0;
    P->nscope = 0;

    expect_punct(P, P_LPAREN, "'('");
    if (is_ident(P,"void") && peek_punct(P,1,P_RPAREN)) {
        adv(P);
    } else if (!is_punct(P,P_RPAREN)) {
        for (;;) {
            kfe_type pt; int c=0;
            char *pn;
            int sz;
            if (!parse_type(P,&pt,&c)) { perr(P,"bad parameter type"); break; }
            pn = (tk(P)->kind==TK_IDENT) ? expect_ident(P,"parameter name") : dupstr("_");
            sz = kfe_type_size(&pt);
            if (sz <= 0) sz = (int)KMETA_PTR_BYTES;
            if (add_symbol(P, pn, pt, 0, sz, 1) < 0) break;
            f->nparams++;
            if (!eat_punct(P,P_COMMA)) break;
        }
    }
    expect_punct(P, P_RPAREN, "')'");
    skip_attributes(P, f);

    /* __launch_bounds__ (before the return type or after the params) */
    if (P->has_pending_wg) {
        f->reqd_wg[0] = P->pending_reqd_wg[0];
        f->reqd_wg[1] = P->pending_reqd_wg[1];
        f->reqd_wg[2] = P->pending_reqd_wg[2];
        f->has_reqd_wg = 1;
        P->has_pending_wg = 0;
    }

    if (is_punct(P, P_SEMI)) {
        adv(P);   /* prototype only */
        f->body = NULL;
        P->curfn = NULL;
        return f;
    }
    f->body = parse_block(P);
    f->frame_size = align_up(P->frame_off, 16);
    f->local_mem_size = align_up(P->local_off, 16);
    P->curfn = NULL;
    return f;
}

/* ---- top level ----------------------------------------------------------- */
static void parse_typedef(Parser *P)
{
    kfe_type t; int c=0;
    adv(P); /* 'typedef' */
    if (!parse_type(P,&t,&c)) { perr(P,"bad typedef"); return; }
    while (tk(P)->kind==TK_IDENT) {
        char *nm = expect_ident(P,"typedef name");
        if (!nm) return;
        if (P->ntdefs < 64) { P->tdefs[P->ntdefs].name = dupstr(nm); P->tdefs[P->ntdefs].type = t; P->ntdefs++; }
        if (is_punct(P,P_LBRACK)) { /* array typedef: treat element type */ adv(P); if(tk(P)->kind==TK_INT)adv(P); expect_punct(P,P_RBRACK,"]"); }
        if (!eat_punct(P,P_COMMA)) break;
    }
    expect_punct(P,P_SEMI,"';'");
}

static void parse_enum(Parser *P)
{
    long long auto_v = 0;
    adv(P); /* 'enum' */
    if (tk(P)->kind==TK_IDENT) adv(P); /* optional tag */
    if (!expect_punct(P,P_LBRACE,"'{'")) return;
    while (!P->has_err && !is_punct(P,P_RBRACE) && tk(P)->kind!=TK_EOF) {
        char *nm = expect_ident(P,"enumerator");
        long long v = auto_v;
        if (!nm) return;
        if (eat_punct(P,P_ASSIGN)) {
            kfe_expr *e = parse_assignment(P);
            if (!const_int(e,&v)) { perr(P,"enum value must be constant"); v = auto_v; }
        }
        add_const_int(P, nm, v);
        auto_v = v + 1;
        if (!eat_punct(P,P_COMMA)) break;
    }
    expect_punct(P,P_RBRACE,"'}'");
    expect_punct(P,P_SEMI,"';'");
}

static void parse_global_var(Parser *P, kfe_type base, char *firstname)
{
    /* base type parsed, first declarator name consumed */
    for (;;) {
        kfe_type t = base;
        char *name = firstname;
        int is_array = 0, alen = 0, elem, bytesz;
        kfe_expr *init = NULL;
        while (is_punct(P,P_MUL)) { adv(P); t.pointer = 1; }
        if (eat_punct(P,P_LBRACK)) {
            is_array = 1;
            if (tk(P)->kind==TK_INT) { alen=(int)tk(P)->ival; adv(P); }
            expect_punct(P,P_RBRACK,"']'");
        }
        elem = kfe_type_size(&t); if (elem<=0) elem=1;
        bytesz = is_array ? elem*alen : elem;
        if (eat_punct(P,P_ASSIGN)) {
            if (is_punct(P,P_LBRACE)) {
                kfe_expr *e = new_expr(E_COMPOUND); e->type = t; adv(P);
                if (!is_punct(P,P_RBRACE)) for(;;){ kfe_expr*v=parse_assignment(P); if(!v)return; if(e->ninit<KFE_MAX_VEC)e->init[e->ninit++]=v; if(!eat_punct(P,P_COMMA))break; }
                expect_punct(P,P_RBRACE,"'}'");
                init = e;
            } else {
                init = parse_assignment(P);
            }
        }
        if (t.is_const && !t.pointer && !is_array && init) {
            long long cv;
            if (const_int(init, &cv)) add_const_int(P, name, cv);
            else if (init->kind == E_CONST_FLOAT) add_const_flt(P, name, init->ld);
        }
        int gi = add_global(P, name, t, is_array, bytesz, init);
        if (gi >= 0 && t.as == KFE_AS_LOCAL && is_array && alen == 0)
            P->prog->globals[gi].is_extern_shared = 1;
        firstname = NULL;
        if (eat_punct(P,P_COMMA)) {
            firstname = expect_ident(P,"global name");
            if (!firstname) return;
            continue;
        }
        break;
    }
    expect_punct(P,P_SEMI,"';'");
}

static void seed_constants(Parser *P)
{
    add_const_flt(P, "M_PI", 3.14159265358979323846);
    add_const_flt(P, "M_PI_F", 3.14159265358979323846f);
    add_const_flt(P, "M_E", 2.7182818284590452354);
    add_const_flt(P, "M_SQRT2", 1.41421356237309504880);
    add_const_flt(P, "INFINITY", 1e50);
    add_const_flt(P, "NAN", 0.0/0.0);
    add_const_int(P, "INT_MAX", 2147483647);
    add_const_int(P, "INT_MIN", (-2147483647-1));
    add_const_int(P, "UINT_MAX", 0xffffffff);
    add_const_int(P, "CHAR_MAX", 127);
    add_const_int(P, "CHAR_MIN", -128);
    add_const_int(P, "CLK_LOCAL_MEM_FENCE", 1);
    add_const_int(P, "CLK_GLOBAL_MEM_FENCE", 2);
    add_const_int(P, "warpSize", 32);
}

/* __launch_bounds__(maxThreads[, minBlocksPerSM]) -> pending reqd wg size.
 * The value is consumed by the next parse_function_rest(). */
static void parse_launch_bounds(Parser *P)
{
    adv(P); /* '__launch_bounds__' */
    if (!is_punct(P, P_LPAREN)) return;
    adv(P);
    {
        long long v;
        kfe_expr *e = parse_assignment(P);
        if (e && const_int(e, &v) && v > 0) {
            P->pending_reqd_wg[0] = (int)v;
            P->pending_reqd_wg[1] = 1;
            P->pending_reqd_wg[2] = 1;
            P->has_pending_wg = 1;
        }
        if (eat_punct(P, P_COMMA)) { kfe_expr *e2 = parse_assignment(P); (void)e2; }
    }
    expect_punct(P, P_RPAREN, "')'");
}

static void skip_qualifier_idents(Parser *P, int *is_kernel, int *is_device)
{
    for (;;) {
        if (is_ident(P,"__kernel") || is_ident(P,"kernel") || is_ident(P,"__global__")) { *is_kernel = 1; adv(P); continue; }
        if (is_ident(P,"__device__")) { *is_device = 1; adv(P); continue; }
        if (is_ident(P,"__host__") || is_ident(P,"__forceinline__") ||
            is_ident(P,"__inline__") || is_ident(P,"inline") || is_ident(P,"static")) { adv(P); continue; }
        if (is_ident(P,"__launch_bounds__")) { parse_launch_bounds(P); continue; }
        if (is_ident(P,"__align__")) { adv(P); skip_balanced(P, P_LPAREN, P_RPAREN); continue; }
        if (is_ident(P,"__attribute__") || is_ident(P,"__attribute")) {
            adv(P);
            skip_balanced(P, P_LPAREN, P_RPAREN);
            continue;
        }
        break;
    }
}

/* ---- function templates (constant integer parameters) -------------------
 * A template<int SEG, ...> __device__ definition is kept as a token span.
 * At a call site name<const, ...>(args) the span is re-parsed with the
 * parameter identifiers substituted by integer literals, so array sizes and
 * arithmetic fold exactly as in a hand-written specialization. */
static int find_template(Parser *P, const char *name)
{
    int i;
    for (i = 0; i < P->ntmpls; i++)
        if (!strcmp(P->tmpls[i].name, name)) return i;
    return -1;
}

/* declarator name of a definition span: first identifier directly followed
 * by '(' (attribute parenthesised groups are skipped) */
static char *template_span_name(Parser *P, int start, int end)
{
    int i;
    for (i = start; i + 1 < end; i++) {
        kfe_token *t = &P->L->toks[i];
        if (t->kind != TK_IDENT) continue;
        if (!strcmp(t->text, "__launch_bounds__") ||
            !strcmp(t->text, "__attribute__") || !strcmp(t->text, "__attribute")) {
            if (i + 1 < end && P->L->toks[i + 1].kind == TK_PUNCT &&
                P->L->toks[i + 1].punct == P_LPAREN) {
                int depth = 1;
                i += 2;
                while (i < end && depth > 0) {
                    if (P->L->toks[i].kind == TK_PUNCT) {
                        if (P->L->toks[i].punct == P_LPAREN) depth++;
                        else if (P->L->toks[i].punct == P_RPAREN) depth--;
                    }
                    i++;
                }
            }
            continue;
        }
        if (P->L->toks[i + 1].kind == TK_PUNCT &&
            P->L->toks[i + 1].punct == P_LPAREN)
            return t->text;
    }
    return NULL;
}

static kfe_function *instantiate_template(Parser *P, int ti,
                                          const long long *args, int nargs)
{
    int i, j, n, nfuncs_before, off;
    kfe_lexer L2 = {0};
    Parser P2;
    kfe_function *f = NULL;
    char mangled[128];
    int is_kernel = 0, is_device = 0;
    kfe_type ret; int c = 0;
    char *name;

    if (nargs != P->tmpls[ti].nparams) {
        perr(P, "template '%s' expects %d arguments, got %d",
             P->tmpls[ti].name, P->tmpls[ti].nparams, nargs);
        return NULL;
    }
    for (i = 0; i < P->ninsts; i++) {
        if (strcmp(P->insts[i].base, P->tmpls[ti].name) ||
            P->insts[i].nargs != nargs) continue;
        for (j = 0; j < nargs; j++)
            if (P->insts[i].args[j] != args[j]) break;
        if (j == nargs) return P->insts[i].fn;
    }
    if (P->inst_depth >= 4) { perr(P, "template instantiation too deep"); return NULL; }
    if (P->ninsts >= 64) { perr(P, "too many template instantiations"); return NULL; }

    n = P->tmpls[ti].tok_end - P->tmpls[ti].tok_start;
    L2.toks = (kfe_token *)calloc((size_t)n + 1, sizeof(kfe_token));
    if (!L2.toks) { perr(P, "out of memory"); return NULL; }
    for (i = 0; i < n; i++) {
        /* use the owned copy: during nested instantiation P->L is the
         * substituted inner lexer, so the original span indices are stale */
        kfe_token *t = P->tmpls[ti].toks ? &P->tmpls[ti].toks[i]
                                        : &P->L->toks[P->tmpls[ti].tok_start + i];
        L2.toks[i] = *t;
        if (t->kind == TK_IDENT) {
            for (j = 0; j < nargs; j++) {
                if (!strcmp(t->text, P->tmpls[ti].params[j])) {
                    L2.toks[i].kind = TK_INT;
                    L2.toks[i].ival = args[j];
                    L2.toks[i].text = NULL;
                    break;
                }
            }
            if (L2.toks[i].kind == TK_IDENT)
                L2.toks[i].text = dupstr(t->text);
        } else if (t->kind == TK_STRING) {
            L2.toks[i].text = dupstr(t->text);
        }
    }
    L2.ntoks = n + 1;   /* trailing zeroed entry is TK_EOF */

    nfuncs_before = P->prog->nfuncs;
    P2 = *P;
    P2.L = &L2;
    P2.curfn = NULL;
    P2.frame_off = 0; P2.local_off = 0;
    P2.sym_visible = 0; P2.nscope = 0;
    P2.has_err = 0; P2.err[0] = 0;
    P2.extern_c_depth = 0;
    P2.in_targs = 0;
    P2.inst_depth = P->inst_depth + 1;

    skip_qualifier_idents(&P2, &is_kernel, &is_device);
    if (!P2.has_err && is_type_start(&P2) && parse_type(&P2, &ret, &c) &&
        tk(&P2)->kind == TK_IDENT) {
        name = expect_ident(&P2, "template function name");
        if (name) {
            off = snprintf(mangled, sizeof mangled, "%s", P->tmpls[ti].name);
            for (j = 0; j < nargs && off < (int)sizeof mangled - 4; j++)
                off += snprintf(mangled + off, sizeof mangled - (size_t)off,
                                "$%lld", args[j]);
            f = parse_function_rest(&P2, 0, 1, ret, mangled);
        }
    }
    if (P2.has_err || !f || !f->body) {
        pwarn(P, "skipping template '%s' instantiation: %s",
              P->tmpls[ti].name, P2.has_err ? P2.err : "bad declaration");
        while (P->prog->nfuncs > nfuncs_before)
            free_function(P->prog->funcs[--P->prog->nfuncs]);
        f = NULL;
    }
    /* nested instantiations and constants discovered in the body persist */
    P->ninsts = P2.ninsts;
    memcpy(P->insts, P2.insts, sizeof(P->insts));
    P->nconsts = P2.nconsts;
    memcpy(P->consts, P2.consts, sizeof(P->consts));
    if (f) {
        i = P->ninsts++;
        P->insts[i].base = dupstr(P->tmpls[ti].name);
        memcpy(P->insts[i].args, args, sizeof(args[0]) * (size_t)nargs);
        P->insts[i].nargs = nargs;
        P->insts[i].fn = f;
    }
    if (P2.warn[0]) {
        size_t wn = strlen(P->warn);
        snprintf(P->warn + wn, sizeof(P->warn) - wn, "%s%s",
                 wn ? "\n" : "", P2.warn);
    }
    kfe_lex_free(&L2);
    return f;
}

/* ---- fixup pass: resolve forward function calls ------------------------- */
static void fixup_expr(kfe_program *prog, kfe_expr *e)
{
    int i;
    if (!e) return;
    fixup_expr(prog, e->a);
    fixup_expr(prog, e->b);
    fixup_expr(prog, e->c);
    for (i = 0; i < e->nargs; i++) fixup_expr(prog, e->args[i]);
    for (i = 0; i < e->ninit; i++) fixup_expr(prog, e->init[i]);
    if (e->kind == E_CALL && !e->is_builtin && !e->callee && e->name) {
        kfe_function *f = kfe_program_find_func(prog, e->name);
        if (f) { e->callee = f; e->type = f->ret; }
    }
}

static void fixup_stmt(kfe_program *prog, kfe_stmt *s)
{
    int i;
    if (!s) return;
    switch (s->kind) {
    case S_BLOCK:
        for (i = 0; i < s->nbody; i++) fixup_stmt(prog, s->body[i]);
        break;
    case S_DECL:   fixup_expr(prog, s->init); break;
    case S_EXPR:   fixup_expr(prog, s->expr); break;
    case S_RETURN: fixup_expr(prog, s->expr); break;
    case S_CASE:   fixup_expr(prog, s->expr); break;
    case S_IF:
        fixup_expr(prog, s->cond); fixup_stmt(prog, s->thenb); fixup_stmt(prog, s->elseb);
        break;
    case S_WHILE: case S_DOWHILE: case S_SWITCH:
        fixup_expr(prog, s->cond); fixup_stmt(prog, s->thenb);
        break;
    case S_FOR:
        fixup_stmt(prog, s->sinit); fixup_expr(prog, s->scond);
        fixup_expr(prog, s->sinc); fixup_stmt(prog, s->sbody);
        break;
    default: break;
    }
}

static void fixup_program(kfe_program *prog)
{
    int i;
    for (i = 0; i < prog->nfuncs; i++)
        if (prog->funcs[i]->body)
            fixup_stmt(prog, prog->funcs[i]->body);
}

/* ---- CUDA: q8b_rows_per_group pragma scan ------------------------------- */
/* The lexer drops comments, so scan the raw (preprocessed) text.  Line numbers
 * match the lexer's physical-line counting (both count '\n' from 1). */
static void scan_pragmas(Parser *P, const char *source)
{
    const char *s = source;
    int line = 1;
    while (*s) {
        if (*s == '\n') { line++; s++; continue; }
        if (strncmp(s, "q8b_rows_per_group", 18) == 0) {
            const char *p = s + 18;
            while (*p==' '||*p=='\t') p++;
            if (isdigit((unsigned char)*p) && P->npragmas < 64) {
                P->pragmas[P->npragmas].line = line;
                P->pragmas[P->npragmas].rows = atoi(p);
                P->pragmas[P->npragmas].grid_stride = 0;
                P->pragmas[P->npragmas].param[0] = '\0';
                /* optional row-count parameter name(s): the launcher sizes
                 * the grid from those arguments (one workgroup per N rows);
                 * several space-separated names flag every row count of a
                 * fused multi-weight kernel (the launch sums them) */
                while (isdigit((unsigned char)*p)) p++;
                while (*p==' '||*p=='\t') p++;
                if (isalpha((unsigned char)*p) || *p=='_') {
                    int n = 0;
                    for (;;) {
                        while ((isalnum((unsigned char)*p) || *p=='_') &&
                               n < 30)
                            P->pragmas[P->npragmas].param[n++] = *p++;
                        /* names stay on the pragma line: a newline ends the
                         * list (the next line is the kernel declaration) */
                        const char *q = p;
                        while (*q==' '||*q=='\t') q++;
                        if (*q=='\n' || *q=='\0' ||
                            !(isalpha((unsigned char)*q) || *q=='_') || n >= 30)
                            break;
                        p = q;
                        P->pragmas[P->npragmas].param[n++] = ' ';
                    }
                    P->pragmas[P->npragmas].param[n] = '\0';
                }
                P->npragmas++;
            }
            s = p;
            continue;
        }
        if (strncmp(s, "v3d_grid_stride", 15) == 0) {
            if (P->npragmas < 64) {
                P->pragmas[P->npragmas].line = line;
                P->pragmas[P->npragmas].rows = 0;
                P->pragmas[P->npragmas].grid_stride = 1;
                P->npragmas++;
            }
            s += 15;
            continue;
        }
        s++;
    }
}

/* Bind each pragma to the first kernel declared after it. */
static void assign_pragmas(Parser *P)
{
    int i, j;
    for (i = 0; i < P->npragmas; i++) {
        kfe_function *best = NULL;
        for (j = 0; j < P->prog->nfuncs; j++) {
            kfe_function *f = P->prog->funcs[j];
            if (!f->is_kernel || !f->body) continue;
            if (f->start_line > P->pragmas[i].line &&
                (!best || f->start_line < best->start_line))
                best = f;
        }
        if (best) {
            if (P->pragmas[i].rows) best->rows_per_group = P->pragmas[i].rows;
            if (P->pragmas[i].rows && P->pragmas[i].param[0])
                snprintf(best->rows_param, sizeof best->rows_param, "%s",
                         P->pragmas[i].param);
            if (P->pragmas[i].grid_stride) best->grid_stride = 1;
        }
    }
}

/* ---- public API ---------------------------------------------------------- */
kfe_program *kfe_parse(const char *source, char *errbuf, size_t errsz)
{
    kfe_lexer lex;
    Parser P;
    kfe_program *prog;

    if (errbuf && errsz) errbuf[0] = '\0';
    if (kfe_lex(&lex, source) != 0) {
        if (errbuf) snprintf(errbuf, errsz, "%s", lex.err);
        kfe_lex_free(&lex);
        return NULL;
    }

    memset(&P, 0, sizeof(P));
    P.L = &lex;
    prog = (kfe_program *)calloc(1, sizeof(*prog));
    if (!prog) { kfe_lex_free(&lex); return NULL; }
    P.prog = prog;
    seed_constants(&P);
    scan_pragmas(&P, source);

    {
        int nfuncs_before = prog->nfuncs;
        int decl_start = P.L->pos;
        while (tk(&P)->kind != TK_EOF) {
            int is_kernel = 0, is_device = 0;
            kfe_type ret; int c = 0;
            char *name;
            if (P.has_err) {
                recover_top(&P, nfuncs_before, decl_start);
                nfuncs_before = prog->nfuncs;
                decl_start = P.L->pos;
                continue;
            }
            decl_start = P.L->pos;
            nfuncs_before = prog->nfuncs;
            /* extern "C" [ { ] linkage specification */
            if (is_ident(&P,"extern") && tkn(&P,1)->kind == TK_STRING) {
                adv(&P); adv(&P);   /* extern "C" */
                if (is_punct(&P, P_LBRACE)) { adv(&P); P.extern_c_depth++; }
                continue;
            }
            if (is_punct(&P, P_RBRACE) && P.extern_c_depth > 0) {
                adv(&P); P.extern_c_depth--; continue;
            }
            /* namespace [ident] { ... } linkage block: treat the contents as
             * translation-unit scope (kudacc has no C++ name mangling). */
            if (is_ident(&P,"namespace")) {
                adv(&P);
                if (tk(&P)->kind == TK_IDENT) adv(&P);
                if (is_punct(&P, P_LBRACE)) { adv(&P); P.extern_c_depth++; }
                continue;
            }
            /* function templates with constant integer parameters are
             * recorded as token spans and instantiated at call sites;
             * anything else stays out of subset (M3 scope) */
            if (is_ident(&P,"template")) {
                int start_pos = P.L->pos;
                char *params[4]; int np = 0; int bad = 0;
                adv(&P);
                if (!is_punct(&P, P_LT)) bad = 1;
                else {
                    adv(&P);
                    for (;;) {
                        if (is_ident(&P,"int")) adv(&P);
                        else if (is_ident(&P,"bool")) adv(&P);
                        else if (is_ident(&P,"unsigned")) {
                            adv(&P);
                            if (is_ident(&P,"int")) adv(&P);
                        } else { bad = 1; break; }
                        if (tk(&P)->kind != TK_IDENT) { bad = 1; break; }
                        if (np < 4) params[np++] = dupstr(tk(&P)->text);
                        adv(&P);
                        if (!eat_punct(&P, P_COMMA)) break;
                    }
                    if (!bad && !is_punct(&P, P_GT)) bad = 1;
                    if (!bad) adv(&P);
                }
                if (!bad && np > 0) {
                    int ts = P.L->pos, te;
                    char *nm;
                    skip_declaration(&P);
                    te = P.L->pos;
                    nm = template_span_name(&P, ts, te);
                    if (nm && P.ntmpls < 32) {
                        int ti = P.ntmpls++;
                        P.tmpls[ti].name = dupstr(nm);
                        memcpy(P.tmpls[ti].params, params,
                               sizeof(params[0]) * (size_t)np);
                        P.tmpls[ti].nparams = np;
                        P.tmpls[ti].tok_start = ts;
                        P.tmpls[ti].tok_end = te;
                        P.tmpls[ti].ntoks = te - ts;
                        P.tmpls[ti].toks = (kfe_token *)calloc(
                            (size_t)(te - ts > 0 ? te - ts : 1), sizeof(kfe_token));
                        if (P.tmpls[ti].toks) {
                            int k;
                            for (k = 0; k < te - ts; k++) {
                                kfe_token *src2 = &P.L->toks[ts + k];
                                P.tmpls[ti].toks[k] = *src2;
                                if (src2->text) P.tmpls[ti].toks[k].text = dupstr(src2->text);
                            }
                        }
                        continue;
                    }
                    pwarn(&P, "skipping template declaration (unsupported form)");
                    while (np > 0) free(params[--np]);
                    continue;
                }
                while (np > 0) free(params[--np]);
                P.L->pos = start_pos;
                pwarn(&P, "skipping template declaration (M3 scope)");
                adv(&P);
                skip_balanced(&P, P_LT, P_GT);
                skip_declaration(&P);
                continue;
            }
            if (is_ident(&P,"using")) {
                pwarn(&P, "skipping using-declaration (out of subset)");
                skip_declaration(&P);
                continue;
            }
            skip_qualifier_idents(&P, &is_kernel, &is_device);
            if (P.has_err) continue;
            if (tk(&P)->kind == TK_EOF) break;
            if (is_ident(&P,"typedef")) { parse_typedef(&P); continue; }
            if (is_ident(&P,"enum"))    { parse_enum(&P); continue; }
            if (is_ident(&P,"struct") && tkn(&P,1)->kind==TK_IDENT && peek_punct(&P,2,P_LBRACE)) {
                char *sn = tkn(&P,1)->text;
                adv(&P); adv(&P);   /* 'struct' name */
                parse_struct_def(&P, sn, 0);
                /* a struct definition may be followed by variable declarations; if
                 * the next token is ';' consume it, else fall through to decl. */
                if (is_punct(&P,P_SEMI)) { adv(&P); continue; }
                /* else: struct-defined type used for a following declaration */
                {
                    kfe_type st = zero_type();
                    st.base = KFE_STRUCT; st.str = find_struct(&P, sn); st.vec = 1;
                    if (tk(&P)->kind==TK_IDENT) {
                        name = expect_ident(&P,"name");
                        parse_global_var(&P, st, name);
                    }
                }
                continue;
            }
            skip_attributes(&P, NULL);
            if (!is_type_start(&P)) { perr(&P, "unexpected token at top level"); continue; }
            if (!parse_type(&P, &ret, &c)) { perr(&P, "bad top-level type"); continue; }
            /* CUDA: __launch_bounds__(N) / __attribute__ may sit between the return
             * type and the declarator name (void __launch_bounds__(128) kernel). */
            skip_attributes(&P, NULL);
            if (tk(&P)->kind != TK_IDENT) { perr(&P, "expected declarator name"); continue; }
            name = expect_ident(&P, "declarator name");
            if (!name) continue;
            if (is_punct(&P, P_LPAREN)) {
                parse_function_rest(&P, is_kernel, is_device, ret, name);
            } else {
                if (is_kernel) { perr(&P, "kernel '%s' has no parameter list", name); continue; }
                parse_global_var(&P, ret, name);
            }
        }
        if (P.has_err)
            recover_top(&P, nfuncs_before, decl_start);
    }

    if (P.warn[0])
        prog->warnings = dupstr(P.warn);

    fixup_program(prog);
    assign_pragmas(&P);
    kfe_lex_free(&lex);
    return prog;
}

static void free_expr(kfe_expr *e)
{
    int i;
    if (!e) return;
    free_expr(e->a); free_expr(e->b); free_expr(e->c);
    for (i = 0; i < e->nargs; i++) free_expr(e->args[i]);
    for (i = 0; i < e->ninit; i++) free_expr(e->init[i]);
    free(e->name);
    free(e);
}

static void free_stmt(kfe_stmt *s)
{
    int i;
    if (!s) return;
    for (i = 0; i < s->nbody; i++) free_stmt(s->body[i]);
    free(s->body);
    free_expr(s->init); free_expr(s->expr); free_expr(s->cond);
    free_expr(s->scond); free_expr(s->sinc);
    free_stmt(s->thenb); free_stmt(s->elseb);
    free_stmt(s->sinit); free_stmt(s->sbody);
    free(s->name);
    free(s);
}

static void free_function(kfe_function *f)
{
    int i;
    if (!f) return;
    free_stmt(f->body);
    for (i = 0; i < f->nsyms; i++) free(f->syms[i].name);
    free(f->name);
    free(f);
}

void kfe_program_free(kfe_program *p)
{
    int i;
    if (!p) return;
    for (i = 0; i < p->nfuncs; i++) free_function(p->funcs[i]);
    free(p->funcs);
    for (i = 0; i < p->nstructs; i++) {
        int j;
        for (j = 0; j < p->structs[i]->nfields; j++) free(p->structs[i]->fields[j].name);
        free(p->structs[i]->name);
        free(p->structs[i]);
    }
    free(p->structs);
    for (i = 0; i < p->nglobals; i++) { free(p->globals[i].name); free(p->globals[i].data); }
    free(p->globals);
    free(p->warnings);
    for (i = 0; i < p->ndropped; i++) {
        free(p->dropped[i].name);
        free(p->dropped[i].reason);
    }
    free(p->dropped);
    free(p);
}

int kfe_program_num_kernels(kfe_program *p)
{
    int i, n = 0;
    if (!p) return 0;
    for (i = 0; i < p->nfuncs; i++) if (p->funcs[i]->is_kernel && p->funcs[i]->body) n++;
    return n;
}

kfe_function *kfe_program_kernel(kfe_program *p, int i)
{
    int k, n = 0;
    if (!p) return NULL;
    for (k = 0; k < p->nfuncs; k++) {
        if (p->funcs[k]->is_kernel && p->funcs[k]->body) {
            if (n == i) return p->funcs[k];
            n++;
        }
    }
    return NULL;
}

kfe_function *kfe_program_find_kernel(kfe_program *p, const char *name)
{
    int i;
    if (!p || !name) return NULL;
    for (i = 0; i < p->nfuncs; i++)
        if (p->funcs[i]->is_kernel && p->funcs[i]->body && !strcmp(p->funcs[i]->name, name))
            return p->funcs[i];
    return NULL;
}

kfe_function *kfe_program_find_func(kfe_program *p, const char *name)
{
    int i;
    if (!p || !name) return NULL;
    for (i = 0; i < p->nfuncs; i++)
        if (p->funcs[i]->name && !strcmp(p->funcs[i]->name, name))
            return p->funcs[i];
    return NULL;
}
