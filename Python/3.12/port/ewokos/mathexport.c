/* mathexport.c - libm surface published to dlopen'd extensions.
 *
 * The libc host export table (libs/dl gen_export.sh) covers EWOK_LIBC only;
 * libm lives in a separate archive (-lopenlibm) and its symbols are not in
 * that table.  Stdlib extensions built as .so may call libm directly
 * (_statistics uses log/sqrt; the _torch sim kernels use the trig/exp/tanh
 * family below), so publish the needed functions as a second static host
 * table from main.c.  Keep it sorted by name (strcmp order) and limited to
 * what extensions actually reference - every entry costs an __asm__ strong
 * reference that pulls the openlibm member into the link.
 */

#include <math.h>
#include <dl/dl.h>

/* EwokOS <math.h> declares the fmaxf family but not fmaf; openlibm
 * provides it (same gap-filler idiom as preinclude.h's constants). */
extern float fmaf(float x, float y, float z);

#define MATH_SYM(fn) { #fn, (uintptr_t)(fn) }

const dl_symbol_t __python_dl_math[] = {
    MATH_SYM(ceil),
    MATH_SYM(cos),
    MATH_SYM(cosf),
    MATH_SYM(expf),
    MATH_SYM(fmaf),
    MATH_SYM(fmaxf),
    MATH_SYM(log),
    MATH_SYM(logf),
    MATH_SYM(powf),
    MATH_SYM(sin),
    MATH_SYM(sinf),
    MATH_SYM(sqrt),
    MATH_SYM(sqrtf),
    MATH_SYM(tanhf),
};

const uint32_t __python_dl_math_count =
    sizeof(__python_dl_math) / sizeof(__python_dl_math[0]);