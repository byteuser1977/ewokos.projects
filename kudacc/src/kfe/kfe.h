/*
 * kfe.h - the CUDA-C subset front-end of kudacc, forked from the OpenCL clc
 * front-end (projects/opencl/libs/opencl/src/clc).  It defines the type system
 * and the AST (expressions, statements, functions, structs) produced by
 * kfe_parse(); the GLSL code generator walks this tree.
 *
 * Scope: the C-style CUDA subset used by the projects/kuda/libs/kuda/ops .cu
 * kernels -- extern "C" kernels, __global__/__device__/__shared__/__constant__,
 * scalar and 1/2/3/4-vector arithmetic, threadIdx/blockIdx/blockDim/gridDim, the
 * CUDA math aliases (*f), warp shuffles, __byte_perm, __syncthreads, unions used
 * as bitcasts, and the fp16 conversion intrinsics.  Anything outside the subset
 * is rejected by the parser with a line: diagnostic in the error buffer.
 *
 * The clc frame-offset memory model is kept (symbols carry byte offsets) but
 * the GLSL backend re-lowers storage: pointers become SSBO byte offsets and
 * __shared__ arrays become GLSL shared blocks.
 */
#ifndef KUDACC_KFE_H
#define KUDACC_KFE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KFE_MAX_VEC     16
#define KFE_MAX_PARAMS  32
#define KFE_MAX_ARGS    24
#define KFE_MAX_FIELDS  32
#define KFE_MAX_SYMS    2048
#define KFE_MAX_GLOBALS 64

/* ---- scalar base types --------------------------------------------------- */
typedef enum {
    KFE_VOID = 0, KFE_BOOL, KFE_CHAR, KFE_UCHAR, KFE_SHORT, KFE_USHORT,
    KFE_INT, KFE_UINT, KFE_LONG, KFE_ULONG, KFE_FLOAT, KFE_DOUBLE, KFE_HALF,
    KFE_SIZE_T, KFE_PTRDIFF_T, KFE_STRUCT,
    KFE_SAMPLER_T, KFE_IMAGE2D_T, KFE_IMAGE3D_T
} kfe_base;

/* ---- address spaces ------------------------------------------------------ */
typedef enum {
    KFE_AS_PRIVATE = 0, KFE_AS_GLOBAL, KFE_AS_CONSTANT, KFE_AS_LOCAL
} kfe_as;

typedef struct kfe_struct kfe_struct;

typedef struct kfe_type {
    kfe_base    base;
    int         vec;        /* 1 (scalar) or 2/3/4/8/16                    */
    int         pointer;    /* 0 = value, 1 = pointer                       */
    int         is_const;   /* const-qualified (pointee for pointers)       */
    kfe_as      as;         /* pointer address space (or value qualifier)   */
    kfe_struct *str;        /* struct definition when base == KFE_STRUCT    */
} kfe_type;

/* ---- struct definition --------------------------------------------------- */
typedef struct kfe_field {
    char       *name;
    kfe_type    type;
    int         offset;
    int         size;
    int         array_len;          /* >1 when this field is an array      */
} kfe_field;

struct kfe_struct {
    char       *name;               /* may be NULL (anonymous)              */
    kfe_field   fields[KFE_MAX_FIELDS];
    int         nfields;
    int         size;
    int         align;
    int         is_union;           /* all fields at offset 0 (bitcast use) */
};

/* CUDA built-in vector variables (E_VAR with cuda_builtin != 0).  All are
 * uint3; blockDim lowers to the baked work-group size, gridDim to uniforms. */
enum {
    KFE_CVAR_NONE = 0,
    KFE_CVAR_THREAD_IDX, KFE_CVAR_BLOCK_IDX, KFE_CVAR_BLOCK_DIM, KFE_CVAR_GRID_DIM
};

/* ---- expression kinds ---------------------------------------------------- */
typedef enum {
    E_CONST_INT, E_CONST_FLOAT, E_VAR, E_ASSIGN, E_BINOP, E_UNOP, E_POSTOP,
    E_CALL, E_INDEX, E_FIELD, E_SWIZZLE, E_CAST, E_TERNARY, E_COMPOUND
} kfe_ekind;

/* ---- operators ----------------------------------------------------------- */
typedef enum {
    OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MOD,
    OP_EQ, OP_NE, OP_LT, OP_LE, OP_GT, OP_GE,
    OP_LAND, OP_LOR, OP_BAND, OP_BOR, OP_BXOR, OP_SHL, OP_SHR,
    OP_ASSIGN, OP_ADD_ASG, OP_SUB_ASG, OP_MUL_ASG, OP_DIV_ASG, OP_MOD_ASG,
    OP_BAND_ASG, OP_BOR_ASG, OP_BXOR_ASG, OP_SHL_ASG, OP_SHR_ASG,
    OP_NEG, OP_LNOT, OP_BNOT, OP_DEREF, OP_ADDR,
    OP_PRE_INC, OP_PRE_DEC, OP_POST_INC, OP_POST_DEC
} kfe_op;

typedef struct kfe_expr kfe_expr;
typedef struct kfe_symbol kfe_symbol;
typedef struct kfe_function kfe_function;
typedef struct kfe_program kfe_program;

struct kfe_expr {
    kfe_ekind   kind;
    kfe_type    type;       /* result type (filled by the parser)           */
    kfe_op      op;         /* E_BINOP / E_UNOP / E_POSTOP / E_ASSIGN       */

    kfe_expr   *a, *b, *c;  /* operands: a=lhs/target, b=rhs, c=ternary-alt */

    long long   li;         /* E_CONST_INT literal                          */
    double      ld;         /* E_CONST_FLOAT literal                        */

    int         sym;        /* E_VAR: index into function symbol table      */
    int         array_len;  /* E_FIELD: array field length, else 0          */
    int         gindex;     /* E_VAR file-scope global slot                 */
    int         is_global;  /* E_VAR resolves to a program global           */
    int         cuda_builtin; /* E_VAR: KFE_CVAR_* built-in variable        */

    char       *name;       /* E_CALL name / E_FIELD field name             */
    kfe_expr   *args[KFE_MAX_ARGS];
    int         nargs;
    int         is_builtin; /* E_CALL resolves to a builtin                 */
    int         builtin_id; /* resolved builtin id (see kfe_builtins.h)     */
    kfe_function *callee;   /* resolved user function (or NULL)             */

    int         field_index;/* E_FIELD struct field slot (-1 for swizzle)   */
    char        swizzle[4]; /* E_SWIZZLE component map                      */
    int         nswiz;

    kfe_expr   *init[KFE_MAX_VEC]; /* E_COMPOUND literal components        */
    int         ninit;
};

/* ---- statement kinds ----------------------------------------------------- */
typedef enum {
    S_BLOCK, S_DECL, S_EXPR, S_IF, S_WHILE, S_DOWHILE, S_FOR,
    S_RETURN, S_BREAK, S_CONTINUE, S_SWITCH, S_CASE, S_DEFAULT
} kfe_skind;

typedef struct kfe_stmt kfe_stmt;
struct kfe_stmt {
    kfe_skind   kind;

    /* S_DECL */
    kfe_type    type;
    char       *name;
    kfe_expr   *init;
    int         is_array;
    int         array_len;
    int         is_extern_shared; /* extern __shared__ T name[];             */
    int         sym;            /* assigned symbol slot                     */

    /* S_BLOCK */
    kfe_stmt  **body;
    int         nbody;

    /* S_EXPR / S_RETURN / S_CASE */
    kfe_expr   *expr;

    /* S_IF / S_WHILE / S_DOWHILE / S_SWITCH */
    kfe_expr   *cond;
    kfe_stmt   *thenb, *elseb;

    /* S_FOR */
    kfe_stmt   *sinit;
    kfe_expr   *scond, *sinc;
    kfe_stmt   *sbody;

    /* S_SWITCH body lives in thenb (a block of S_CASE/S_DEFAULT) */
};

/* ---- symbols (params + locals, resolved at parse time) ------------------- */
struct kfe_symbol {
    char       *name;
    kfe_type    type;
    int         offset;     /* byte offset in the function frame            */
    int         size;       /* bytes occupied                               */
    int         is_param;
    int         is_array;   /* aggregate stored in frame; value is pointer  */
    int         array_dim1; /* 2D array inner extent (flattened); 0 = 1D    */
    int         is_extern_shared; /* dynamic shared memory (extern __shared__) */
    int         param_index;
    int         hidden;     /* name closed by scope_leave; slot stays live  */
};

/* ---- functions ----------------------------------------------------------- */
struct kfe_function {
    char       *name;
    int         is_kernel;
    int         is_device;      /* __device__ helper (inlined by codegen)    */
    kfe_type    ret;
    kfe_symbol  syms[KFE_MAX_SYMS];
    int         nsyms;
    int         nparams;
    int         frame_size;
    int         local_mem_size;  /* statically-declared __local bytes        */
    kfe_stmt   *body;            /* S_BLOCK                                  */
    char        attrs[64];       /* reqd_work_group_size etc. (informational)*/
    int         reqd_wg[3];      /* 0 when unspecified; __launch_bounds__    */
    int         has_reqd_wg;
    int         rows_per_group;  /* "// q8b_rows_per_group N" pragma, 0=none */
    char        rows_param[32];  /* optional row-count param name in the
                                  * pragma; codegen flags it KMETA_PARAM_ROWS */
    int         grid_stride;     /* "// v3d_grid_stride" pragma: launcher may
                                  * collapse the dispatch grid (kernel loops
                                  * over its output with a gridDim stride)   */
    int         start_line;      /* first token line (pragma association)    */
};

/* ---- file-scope variable (allocated + constant-initialised at parse) ----- */
typedef struct kfe_global {
    char       *name;
    kfe_type    type;
    void       *data;       /* owned storage                                */
    int         size;
    int         is_array;
    int         is_extern_shared; /* file-scope extern __shared__ T name[]; */
} kfe_global;

/* ---- program (translation unit) ----------------------------------------- */
/* A __global__ declaration the frontend could not parse.  Coverage accounting
 * needs the kernel name, not just a line number in a warning string. */
typedef struct kfe_dropped {
    char *name;
    char *reason;
} kfe_dropped;

struct kfe_program {
    kfe_function **funcs;
    int            nfuncs;
    kfe_struct   **structs;
    int            nstructs;
    kfe_global    *globals;
    int            nglobals;
    /* constant expressions folded at parse time are baked into the AST */
    char          *warnings;   /* skipped out-of-subset declarations, or NULL */
    kfe_dropped   *dropped;    /* __global__ declarations lost in the frontend */
    int            ndropped;
};

/* ---- value model (interpreter temporaries) ------------------------------ */
typedef struct kfe_value {
    kfe_type    type;
    double      f[KFE_MAX_VEC];   /* floating lanes                         */
    long long   i[KFE_MAX_VEC];   /* integer lanes; pointers as uintptr_t   */
} kfe_value;

/* ---- front-end API ------------------------------------------------------ */
kfe_program *kfe_parse(const char *source, char *errbuf, size_t errsz);
void         kfe_program_free(kfe_program *p);

int          kfe_program_num_kernels(kfe_program *p);
kfe_function *kfe_program_kernel(kfe_program *p, int i);
kfe_function *kfe_program_find_kernel(kfe_program *p, const char *name);
kfe_function *kfe_program_find_func(kfe_program *p, const char *name);

/* type helpers */
int          kfe_type_size(const kfe_type *t);
int          kfe_type_align(const kfe_type *t);
int          kfe_type_is_float(const kfe_type *t);
int          kfe_type_is_signed(const kfe_type *t);
int          kfe_type_is_pointer(const kfe_type *t);
int          kfe_type_is_vector(const kfe_type *t);
const char  *kfe_type_name(const kfe_type *t);   /* canonical spelling       */

#ifdef __cplusplus
}
#endif

#endif /* KUDACC_KFE_H */
