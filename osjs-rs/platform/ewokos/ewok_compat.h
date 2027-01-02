/* Minimal compatibility force-include for cross-compiling third-party C
 * crates (QuickJS, zstd, onig) against EwokOS SDK headers with GCC 14. */
#ifndef EWOK_COMPAT_H
#define EWOK_COMPAT_H

#include <pthread.h>
#include <time.h>

#ifndef alloca
#define alloca(n) __builtin_alloca(n)
#endif

static inline int ewok_compat_condattr_setclock(pthread_condattr_t* a, clockid_t c) {
    (void)a;
    (void)c;
    return 0;
}
#define pthread_condattr_setclock(a, c) ewok_compat_condattr_setclock((a), (c))

#endif /* EWOK_COMPAT_H */
