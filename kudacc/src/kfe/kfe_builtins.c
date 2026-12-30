/*
 * kfe_builtins.c - the builtin name -> id table used by the kudacc parser.
 * Forked from OpenCL clc_builtins.c and extended with the CUDA-C surface: the
 * float-suffixed math aliases (sqrtf/expf/...), the fast-math __-prefixed
 * variants, and the genuinely CUDA-only intrinsics (warp shuffles, __byte_perm,
 * __float2int_rn, fp16 conversions).  The convert / as / vload / vstore / make_
 * families are recognised structurally by the parser (they return BI_NONE
 * here).  This file is purely name resolution; lowering lives in the GLSL
 * code generator.
 */
#include "kfe_builtins.h"
#include <string.h>

typedef struct { const char *name; int id; } bi_entry;

static const bi_entry g_builtins[] = {
    /* work-item / sync */
    { "get_global_id", BI_GET_GLOBAL_ID },
    { "get_global_size", BI_GET_GLOBAL_SIZE },
    { "get_global_offset", BI_GET_GLOBAL_OFFSET },
    { "get_local_id", BI_GET_LOCAL_ID },
    { "get_local_size", BI_GET_LOCAL_SIZE },
    { "get_group_id", BI_GET_GROUP_ID },
    { "get_num_groups", BI_GET_NUM_GROUPS },
    { "get_work_dim", BI_GET_WORK_DIM },
    { "barrier", BI_BARRIER },

    /* math */
    { "sqrt", BI_SQRT }, { "rsqrt", BI_RSQRT }, { "fabs", BI_FABS },
    { "floor", BI_FLOOR }, { "ceil", BI_CEIL }, { "round", BI_ROUND },
    { "trunc", BI_TRUNC }, { "rint", BI_RINT },
    { "fmin", BI_FMIN }, { "fmax", BI_FMAX },
    { "pow", BI_POW }, { "pown", BI_POWN }, { "powr", BI_POWR },
    { "exp", BI_EXP }, { "exp2", BI_EXP2 }, { "exp10", BI_EXP10 }, { "expm1", BI_EXPM1 },
    { "log", BI_LOG }, { "log2", BI_LOG2 }, { "log10", BI_LOG10 }, { "log1p", BI_LOG1P },
    { "sin", BI_SIN }, { "cos", BI_COS }, { "tan", BI_TAN },
    { "asin", BI_ASIN }, { "acos", BI_ACOS }, { "atan", BI_ATAN }, { "atan2", BI_ATAN2 },
    { "sinh", BI_SINH }, { "cosh", BI_COSH }, { "tanh", BI_TANH },
    { "asinh", BI_ASINH }, { "acosh", BI_ACOSH }, { "atanh", BI_ATANH },
    { "mad", BI_MAD }, { "fma", BI_FMA }, { "hypot", BI_HYPOT }, { "cbrt", BI_CBRT },
    { "degrees", BI_DEGREES }, { "radians", BI_RADIANS }, { "sign", BI_SIGN },
    { "copysign", BI_COPYSIGN }, { "fdim", BI_FDIM }, { "sincos", BI_SINCOS },

    /* integer / common */
    { "abs", BI_ABS }, { "abs_diff", BI_ABS_DIFF },
    { "min", BI_MIN }, { "max", BI_MAX }, { "clamp", BI_CLAMP }, { "mix", BI_MIX },
    { "step", BI_STEP }, { "smoothstep", BI_SMOOTHSTEP },
    { "mul_hi", BI_MUL_HI }, { "mad_hi", BI_MAD_HI }, { "mad24", BI_MAD24 },
    { "mul24", BI_MUL24 }, { "rotate", BI_ROTATE },
    { "add_sat", BI_ADD_SAT }, { "sub_sat", BI_SUB_SAT }, { "mad_sat", BI_MAD_SAT },
    { "clz", BI_CLZ }, { "popcount", BI_POPCOUNT }, { "upsample", BI_UPSAMPLE },

    /* geometric */
    { "dot", BI_DOT }, { "length", BI_LENGTH }, { "distance", BI_DISTANCE },
    { "normalize", BI_NORMALIZE }, { "cross", BI_CROSS },
    { "fast_length", BI_FAST_LENGTH }, { "fast_distance", BI_FAST_DISTANCE },
    { "fast_normalize", BI_FAST_NORMALIZE },

    /* relational */
    { "isequal", BI_ISEQUAL }, { "isnotequal", BI_ISNOTEQUAL },
    { "isgreater", BI_ISGREATER }, { "isgreaterequal", BI_ISGREATEREQUAL },
    { "isless", BI_ISLESS }, { "islessequal", BI_ISLESSEQUAL },
    { "islessgreater", BI_ISLESSGREATER },
    { "isfinite", BI_ISFINITE }, { "isinf", BI_ISINF }, { "isnan", BI_ISNAN },
    { "isnormal", BI_ISNORMAL }, { "isordered", BI_ISORDERED },
    { "isunordered", BI_ISUNORDERED }, { "signbit", BI_SIGNBIT },
    { "any", BI_ANY }, { "all", BI_ALL },
    { "bitselect", BI_BITSELECT }, { "select", BI_SELECT },

    /* ---- CUDA float-suffixed math aliases (map to the OpenCL ids) ------ */
    { "sqrtf", BI_SQRT }, { "rsqrtf", BI_RSQRT }, { "fabsf", BI_FABS },
    { "floorf", BI_FLOOR }, { "ceilf", BI_CEIL }, { "roundf", BI_ROUND },
    { "truncf", BI_TRUNC }, { "rintf", BI_RINT },
    { "fminf", BI_FMIN }, { "fmaxf", BI_FMAX },
    { "powf", BI_POW }, { "expf", BI_EXP }, { "exp2f", BI_EXP2 },
    { "exp10f", BI_EXP10 }, { "expm1f", BI_EXPM1 },
    { "logf", BI_LOG }, { "log2f", BI_LOG2 }, { "log10f", BI_LOG10 },
    { "log1pf", BI_LOG1P },
    { "sinf", BI_SIN }, { "cosf", BI_COS }, { "tanf", BI_TAN },
    { "asinf", BI_ASIN }, { "acosf", BI_ACOS }, { "atanf", BI_ATAN },
    { "atan2f", BI_ATAN2 },
    { "sinhf", BI_SINH }, { "coshf", BI_COSH }, { "tanhf", BI_TANH },
    { "fmaf", BI_FMA }, { "__fmaf_rn", BI_FMA }, { "hypotf", BI_HYPOT }, { "cbrtf", BI_CBRT },
    { "copysignf", BI_COPYSIGN }, { "fdimf", BI_FDIM },
    { "sincosf", BI_SINCOS },

    /* ---- CUDA fast/approximate math (__-prefixed) --------------------- */
    { "__expf", BI_EXP }, { "__exp2f", BI_EXP2 }, { "__exp10f", BI_EXP10 },
    { "__fadd_rn", BI_FADD_RN }, { "__fsub_rn", BI_FSUB_RN }, { "__fmul_rn", BI_FMUL_RN },
    { "__logf", BI_LOG }, { "__log2f", BI_LOG2 }, { "__log10f", BI_LOG10 },
    { "__sinf", BI_SIN }, { "__cosf", BI_COS }, { "__tanf", BI_TAN },
    { "__powf", BI_POW }, { "__fdividef", BI_FDIV }, { "__frcp_rn", BI_FRCP },
    { "__fsqrt_rn", BI_SQRT }, { "__frsqrt_rn", BI_RSQRT },

    /* ---- CUDA-only intrinsics ----------------------------------------- */
    { "__syncthreads", BI_BARRIER },
    { "__threadfence", BI_THREADFENCE },
    { "__syncwarp", BI_SYNCWARP },
    { "__float2int_rn", BI_F2I_RN },
    { "__byte_perm", BI_BYTE_PERM },
    { "__shfl_sync", BI_SHFL },
    { "__shfl_xor_sync", BI_SHFL_XOR },
    { "__shfl_down_sync", BI_SHFL_DOWN },
    { "__shfl_up_sync", BI_SHFL_UP },
    { "__half2float", BI_H2F },
    { "__float2half", BI_F2H }, { "__float2half_rn", BI_F2H },
    { "__ushort_as_half", BI_USHORT_AS_HALF },
    { "__half_as_ushort", BI_HALF_AS_USHORT },
    { "atomicAdd", BI_ATOMIC_ADD },
    { "atomicSub", BI_ATOMIC_SUB },
    { "atomicExch", BI_ATOMIC_EXCH },
    { "atomicMin", BI_ATOMIC_MIN },
    { "atomicMax", BI_ATOMIC_MAX },
    { "atomicAnd", BI_ATOMIC_AND },
    { "atomicOr", BI_ATOMIC_OR },
    { "atomicXor", BI_ATOMIC_XOR },
    { "atomicCAS", BI_ATOMIC_CAS },
    { "__ballot_sync", BI_BALLOT_SYNC },
    { "__any_sync", BI_ANY_SYNC },
    { "__all_sync", BI_ALL_SYNC },
    { "__activemask", BI_ACTIVEMASK },
    { "__float_as_int", BI_FLOAT_AS_INT },
    { "__int_as_float", BI_INT_AS_FLOAT },
    { "__float_as_uint", BI_FLOAT_AS_UINT },
    { "__uint_as_float", BI_UINT_AS_FLOAT },
    { "__brev", BI_BREV },
    { "__ffs", BI_FFS },
    { "__popc", BI_POPCOUNT },
    { "__popcll", BI_POPCLL },
    { "__clz", BI_CLZ },
    { "__clzll", BI_CLZLL },
    { "__halves2half2", BI_HALVES2HALF2 },
    { "__low2float", BI_LOW2FLOAT },
    { "__high2float", BI_HIGH2FLOAT },
    { "__low2half", BI_LOW2HALF },
    { "__high2half", BI_HIGH2HALF },
    { "__float22half2_rn", BI_FLOAT22HALF2 },
    { "__float2half2_rn", BI_FLOAT2HALF2 },
    { "__half22float2", BI_HALF22FLOAT2 },
    { "__hadd2", BI_HADD2 },
    { "__hsub2", BI_HSUB2 },
    { "__hmul2", BI_HMUL2 },
    { "__hfma2", BI_HFMA2 },
    { "__hneg2", BI_HNEG2 },
    { "__hadd", BI_HADD },
    { "__hsub", BI_HSUB },
    { "__hmul", BI_HMUL },
    { "__hfma", BI_HFMA },
    { "__dp4a", BI_DP4A },
    { "clock", BI_CLOCK }, { "__clock", BI_CLOCK },

    { NULL, BI_NONE }
};

int kfe_builtin_lookup(const char *name)
{
    int i;
    if (!name) return BI_NONE;
    for (i = 0; g_builtins[i].name; i++)
        if (!strcmp(g_builtins[i].name, name))
            return g_builtins[i].id;
    return BI_NONE;
}
