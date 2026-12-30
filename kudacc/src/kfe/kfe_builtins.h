/*
 * kfe_builtins.h - the OpenCL-C builtin library surface shared by the parser
 * (name -> id resolution) and the interpreter (id -> implementation).  Names
 * that begin with "convert_"/"as_" and the vload/vstore families are handled
 * structurally (the target type is carried on the call expression) rather than
 * enumerated per type.
 */
#ifndef KUDACC_KFE_BUILTINS_H
#define KUDACC_KFE_BUILTINS_H

typedef enum {
    BI_NONE = 0,

    /* work-item / synchronization */
    BI_GET_GLOBAL_ID, BI_GET_GLOBAL_SIZE, BI_GET_GLOBAL_OFFSET,
    BI_GET_LOCAL_ID, BI_GET_LOCAL_SIZE, BI_GET_GROUP_ID, BI_GET_NUM_GROUPS,
    BI_GET_WORK_DIM, BI_BARRIER,

    /* math (float) */
    BI_SQRT, BI_RSQRT, BI_FABS, BI_FLOOR, BI_CEIL, BI_ROUND, BI_TRUNC,
    BI_RINT, BI_FMIN, BI_FMAX, BI_POW, BI_POWN, BI_POWR, BI_EXP, BI_EXP2,
    BI_EXP10, BI_EXPM1, BI_LOG, BI_LOG2, BI_LOG10, BI_LOG1P, BI_SIN, BI_COS,
    BI_TAN, BI_ASIN, BI_ACOS, BI_ATAN, BI_ATAN2, BI_SINH, BI_COSH, BI_TANH,
    BI_ASINH, BI_ACOSH, BI_ATANH, BI_MAD, BI_FMA, BI_HYPOT, BI_CBRT,
    BI_DEGREES, BI_RADIANS, BI_SIGN, BI_COPYSIGN, BI_FDIM, BI_SINCOS,

    /* integer / common */
    BI_ABS, BI_ABS_DIFF, BI_MIN, BI_MAX, BI_CLAMP, BI_MIX, BI_STEP,
    BI_SMOOTHSTEP, BI_MUL_HI, BI_MAD_HI, BI_MAD24, BI_MUL24, BI_ROTATE,
    BI_ADD_SAT, BI_SUB_SAT, BI_CLZ, BI_POPCOUNT, BI_UPSAMPLE, BI_MAD_SAT,

    /* geometric */
    BI_DOT, BI_LENGTH, BI_DISTANCE, BI_NORMALIZE, BI_CROSS,
    BI_FAST_LENGTH, BI_FAST_DISTANCE, BI_FAST_NORMALIZE,

    /* relational */
    BI_ISEQUAL, BI_ISNOTEQUAL, BI_ISGREATER, BI_ISGREATEREQUAL, BI_ISLESS,
    BI_ISLESSEQUAL, BI_ISLESSGREATER, BI_ISFINITE, BI_ISINF, BI_ISNAN,
    BI_ISNORMAL, BI_ISORDERED, BI_ISUNORDERED, BI_SIGNBIT, BI_ANY, BI_ALL,
    BI_BITSELECT, BI_SELECT,

    /* structural (target type carried on expr->type) */
    BI_CONVERT, BI_AS, BI_VLOAD, BI_VSTORE,

    /* misc */
    BI_PRINTF,

    /* ---- CUDA extensions (kudacc) ------------------------------------- */
    /* fast/approximate float math aliases resolve to the same ids as their
     * OpenCL counterparts via the *f table below; these are the genuinely
     * CUDA-only intrinsics. */
    BI_F2I_RN,          /* __float2int_rn: round-to-nearest float -> int      */
    BI_FADD_RN,         /* __fadd_rn(a,b): round-to-nearest add               */
    BI_FSUB_RN,         /* __fsub_rn(a,b): round-to-nearest sub               */
    BI_FMUL_RN,         /* __fmul_rn(a,b): round-to-nearest mul               */
    BI_BYTE_PERM,       /* __byte_perm(a,b,s): byte selector                  */
    BI_SHFL,            /* __shfl_sync(mask,v,srcLane)                        */
    BI_SHFL_XOR,        /* __shfl_xor_sync(mask,v,laneMask)                   */
    BI_SHFL_DOWN,       /* __shfl_down_sync(mask,v,delta)                     */
    BI_SHFL_UP,         /* __shfl_up_sync(mask,v,delta)                       */
    BI_SYNCWARP,        /* __syncwarp(mask)                                   */
    BI_THREADFENCE,     /* __threadfence()  — device-scope memory fence        */
    BI_H2F,             /* __half2float(h)                                    */
    BI_F2H,             /* __float2half(f) / __float2half_rn                  */
    BI_USHORT_AS_HALF,  /* __ushort_as_half(u): bit reinterpret               */
    BI_HALF_AS_USHORT,  /* __half_as_ushort(h)                                */
    BI_FDIV,            /* __fdividef(a,b): fast divide                       */
    BI_FRCP,            /* __frcp_rn / rcp                                    */
    BI_MAKE_VEC,         /* make_floatN / make_intN / make_uintN constructors  */
    BI_IMMA,            /* inline PTX mma.sync.m16n8k64 u4/s4 (desugared asm) */
    BI_IMMA8,           /* m16n8k32 u8/s8 or s8/s8, variant in args[11] */
    BI_OMMA,            /* sm_121a block-scaled FP4 MMA m16n8k64 (inline asm) */

    /* CUDA atomics / warp votes / bitcasts / half2 (kudacc RV + GLSL) */
    BI_ATOMIC_ADD,      /* atomicAdd(ptr, val)                                */
    BI_ATOMIC_SUB,      /* atomicSub(ptr, val)                                */
    BI_ATOMIC_EXCH,     /* atomicExch(ptr, val)                               */
    BI_ATOMIC_MIN,      /* atomicMin(ptr, val)                                */
    BI_ATOMIC_MAX,      /* atomicMax(ptr, val)                                */
    BI_ATOMIC_AND,      /* atomicAnd(ptr, val)                                */
    BI_ATOMIC_OR,       /* atomicOr(ptr, val)                                 */
    BI_ATOMIC_XOR,      /* atomicXor(ptr, val)                                */
    BI_ATOMIC_CAS,      /* atomicCAS(ptr, cmp, val)                           */

    /* warp vote / mask */
    BI_BALLOT_SYNC,     /* __ballot_sync(mask, pred)                          */
    BI_ANY_SYNC,        /* __any_sync(mask, pred)                             */
    BI_ALL_SYNC,        /* __all_sync(mask, pred)                             */
    BI_ACTIVEMASK,      /* __activemask()                                     */

    /* bitcasts & bit manipulation */
    BI_FLOAT_AS_INT,    /* __float_as_int(f)                                  */
    BI_INT_AS_FLOAT,    /* __int_as_float(i)                                  */
    BI_FLOAT_AS_UINT,   /* __float_as_uint(f)                                 */
    BI_UINT_AS_FLOAT,   /* __uint_as_float(u)                                 */
    BI_BREV,            /* __brev(u)                                          */
    BI_FFS,             /* __ffs(i)                                           */
    BI_POPCLL,          /* __popcll(ull)                                      */
    BI_CLZLL,           /* __clzll(ll)                                        */

    /* half & half2 arithmetic / pack-unpack (Zfh / Zvfh) */
    BI_HALVES2HALF2,    /* __halves2half2(a, b)                               */
    BI_LOW2FLOAT,       /* __low2float(h2)                                    */
    BI_HIGH2FLOAT,      /* __high2float(h2)                                   */
    BI_LOW2HALF,        /* __low2half(h2)                                     */
    BI_HIGH2HALF,       /* __high2half(h2)                                    */
    BI_FLOAT22HALF2,    /* __float22half2_rn(f2)                              */
    BI_FLOAT2HALF2,     /* __float2half2_rn(f)                                */
    BI_HALF22FLOAT2,    /* __half22float2(h2)                                 */
    BI_HADD2,           /* __hadd2(a, b)                                      */
    BI_HSUB2,           /* __hsub2(a, b)                                      */
    BI_HMUL2,           /* __hmul2(a, b)                                      */
    BI_HFMA2,           /* __hfma2(a, b, c)                                   */
    BI_HNEG2,           /* __hneg2(a)                                         */
    BI_HADD,            /* __hadd(a, b)                                       */
    BI_HSUB,            /* __hsub(a, b)                                       */
    BI_HMUL,            /* __hmul(a, b)                                       */
    BI_HFMA,            /* __hfma(a, b, c)                                    */
    BI_DP4A             /* __dp4a(a, b, c): 4-way 8-bit integer dot-add       */,
    BI_CLOCK            /* clock() / __clock(): SM cycle counter, for timing  */
} kfe_builtin;

/* Resolve a builtin name to its id, or BI_NONE if the name is not a builtin.
 * For the convert / as / vload / vstore families the base id is returned and the
 * caller decodes the concrete type/width from the name. */
int kfe_builtin_lookup(const char *name);

#endif /* KUDACC_KFE_BUILTINS_H */
