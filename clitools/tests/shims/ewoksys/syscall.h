#ifndef SHIM_SYSCALL_H
#define SHIM_SYSCALL_H
#include <sysinfo.h>
#define SYS_GET_SYS_STATE 9001
#define SYS_PROC_GET_CMD 9002
long syscall1(long num, ewokos_addr_t arg);
long syscall3(long num, ewokos_addr_t a, ewokos_addr_t b, ewokos_addr_t c);
#endif
