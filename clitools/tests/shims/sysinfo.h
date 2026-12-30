#ifndef SHIM_SYSINFO_H
#define SHIM_SYSINFO_H
#include <stdint.h>

typedef unsigned long long ewokos_addr_t;
#define SYS_INFO_MAX_CORES 256

typedef struct {
	ewokos_addr_t free;
	ewokos_addr_t kfree;
	ewokos_addr_t shared;
} mem_info_t;

typedef struct {
	char machine[32];
	char arch[16];
	ewokos_addr_t total_phy_mem_size;
	ewokos_addr_t total_usable_mem_size;
	ewokos_addr_t phy_offset;
	ewokos_addr_t allocable_phy_mem_top;
	ewokos_addr_t allocable_phy_mem_base;
	uint32_t cores;
	uint32_t core_idles[SYS_INFO_MAX_CORES];
	uint32_t core_procs[SYS_INFO_MAX_CORES];
	uint32_t core_kernels[SYS_INFO_MAX_CORES];
	uint32_t max_task_num;
	uint32_t page_size;
} sys_info_t;

typedef struct {
	mem_info_t mem;
	uint64_t kernel_usec;
	uint32_t svc_total;
	ewokos_addr_t dma_used;
	ewokos_addr_t free_1k;
	ewokos_addr_t allocable_ram;
	ewokos_addr_t kernel_ram;
} sys_state_t;
#endif
