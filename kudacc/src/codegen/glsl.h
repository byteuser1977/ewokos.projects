/*
 * glsl.h - kudacc CUDA -> GLSL ES 3.10 compute code generator.  Walks the kfe
 * AST for one __global__ kernel and emits a compute shader the on-device mesa
 * compiler accepts through pglc_compile_compute_raw(), plus the kmeta record
 * both backends consume.  See src/codegen/glsl.c for the lowering model.
 */
#ifndef KUDACC_GLSL_H
#define KUDACC_GLSL_H

#include "../kfe/kfe.h"
#include "../kmeta.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Select fp64 carrying for the target about to be generated: 1 keeps `double`
 * end to end (backend has native fp64), 0 keeps the declared narrowing. */
void kudacc_glsl_set_fp64(int on);

/* Select native prmt/imma intrinsics (1 = NV backend; 0 = lower __byte_perm
 * portably in GLSL and decline inline-PTX mma.sync). */
void kudacc_glsl_set_prmt(int on);
void kudacc_glsl_set_word_index(int on);

/* Emit GLSL for one kernel.  Returns malloc'd shader text (caller frees) or
 * NULL with a diagnostic in err.  Fills *meta (name, params, local_size,
 * shared_size, rows_per_group, grid_dim_present, ...).  uniform_dword and
 * blob fields are left for the backend to fill via reflection. */
char *kudacc_glsl_kernel(kfe_program *prog, kfe_function *kernel,
                         struct kmeta_kernel *meta, char *err, size_t errsz,
                         unsigned profile);

/* Build the complete binary sidecar (kmeta_header + records + GLSL payload)
 * for every kernel in prog.  Returns malloc'd bytes (caller frees) and sets
 * *out_bytes, or NULL with err.  Skips out-of-subset kernels with a warning
 * collected in err only when ALL kernels decline. */
uint8_t *kudacc_glsl_sidecar(kfe_program *prog, size_t *out_bytes,
                             char *err, size_t errsz);

/* A kernel codegen declined, with the lowering diagnostic that caused it. */
struct kudacc_decline {
    char name[KMETA_NAME_MAX];
    char reason[256];
};

/* Same as kudacc_glsl_sidecar, but also reports every declined kernel so the
 * driver can attribute each loss to a capability instead of trusting a
 * kernel count.  declines/ndeclines may be NULL; caller frees *declines.
 * notes (optional) receives one line per kernel whose 64-bit types were
 * narrowed to 32 bits, so the narrowing is declared rather than silent. */
uint8_t *kudacc_glsl_sidecar_ex(kfe_program *prog, size_t *out_bytes,
                                char *err, size_t errsz,
                                struct kudacc_decline **declines,
                                int *ndeclines,
                                char *notes, size_t notessz,
                                unsigned profile);

#ifdef __cplusplus
}
#endif

#endif /* KUDACC_GLSL_H */