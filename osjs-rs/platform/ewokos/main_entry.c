/* Native EwokOS entry point for /bin/osjs-session.
 * Initializes the unified TPIDR_EL0 TLS block and runs the Rust session on a
 * dedicated 1 MiB stack with a guard page, matching the proven nshdesk layout. */
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

#include <ewoksys/proc.h>

extern void ewok_tls_init_current_thread(void);
extern void ewok_set_main_stack_bounds(void* base, size_t size);
extern int32_t osjs_session_main(int32_t argc, const char* const* argv);

#define OSJS_MAIN_STACK_BYTES (1024u * 1024u)

#if defined(__aarch64__)
extern int32_t osjs_call_on_stack(int32_t argc, const char* const* argv,
                                  uintptr_t new_sp,
                                  int32_t (*fn)(int32_t, const char* const*));
__asm__(
    ".text\n"
    ".align 2\n"
    ".global osjs_call_on_stack\n"
    ".type osjs_call_on_stack, %function\n"
    "osjs_call_on_stack:\n"
    "    stp x29, x30, [sp, #-32]!\n"
    "    str x19, [sp, #16]\n"
    "    mov x29, sp\n"
    "    mov x19, sp\n"
    "    mov sp, x2\n"
    "    blr x3\n"
    "    mov sp, x19\n"
    "    ldr x19, [sp, #16]\n"
    "    ldp x29, x30, [sp], #32\n"
    "    ret\n"
    ".size osjs_call_on_stack, .-osjs_call_on_stack\n"
);

static int32_t osjs_run_on_large_stack(int32_t argc, const char* const* argv) {
    int pg = getpagesize();
    size_t guard = (pg > 0) ? (size_t)pg : 4096u;
    size_t map_len = guard + OSJS_MAIN_STACK_BYTES;
    void* mapped = mmap(NULL, map_len, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapped != MAP_FAILED && mapped != NULL) {
        (void)mprotect(mapped, guard, PROT_NONE);
        uintptr_t usable_base = (uintptr_t)mapped + guard;
        uintptr_t top = (usable_base + OSJS_MAIN_STACK_BYTES) & ~(uintptr_t)15u;
        ewok_set_main_stack_bounds((void*)usable_base, OSJS_MAIN_STACK_BYTES);
        int32_t rc = osjs_call_on_stack(argc, argv, top, osjs_session_main);
        ewok_set_main_stack_bounds(NULL, 0);
        (void)munmap(mapped, map_len);
        return rc;
    }

    void* heap_stk = malloc(OSJS_MAIN_STACK_BYTES);
    if (heap_stk != NULL) {
        uintptr_t usable_base = (uintptr_t)heap_stk;
        uintptr_t top = (usable_base + OSJS_MAIN_STACK_BYTES) & ~(uintptr_t)15u;
        ewok_set_main_stack_bounds((void*)usable_base, OSJS_MAIN_STACK_BYTES);
        int32_t rc = osjs_call_on_stack(argc, argv, top, osjs_session_main);
        ewok_set_main_stack_bounds(NULL, 0);
        free(heap_stk);
        return rc;
    }
    return osjs_session_main(argc, argv);
}
#else
static int32_t osjs_run_on_large_stack(int32_t argc, const char* const* argv) {
    return osjs_session_main(argc, argv);
}
#endif

int main(int argc, char** argv) {
    ewok_tls_init_current_thread();
    return (int)osjs_run_on_large_stack((int32_t)argc, (const char* const*)argv);
}
