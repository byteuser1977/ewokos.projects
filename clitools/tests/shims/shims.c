#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sysinfo.h>
#include <ewoksys/syscall.h>
#include <ewoksys/sys.h>
#include <ewoksys/vfs.h>
#include <ewoksys/ipc.h>
#include <ewoksys/vdevice.h>

#define MB (1024ULL * 1024ULL)

int sys_get_sys_info(sys_info_t* info) {
	memset(info, 0, sizeof(*info));
	snprintf(info->machine, sizeof(info->machine), "virt");
	snprintf(info->arch, sizeof(info->arch), "aarch64");
	info->phy_offset = 0;
	info->allocable_phy_mem_base = 16 * MB;
	info->allocable_phy_mem_top = 80 * MB; /* span 64MB */
	info->total_usable_mem_size = 80 * MB;
	info->cores = 2;
	info->core_idles[0] = 500000;  /* 50% busy */
	info->core_idles[1] = 1000000; /* idle */
	info->max_task_num = 64;
	info->page_size = 4096;
	return 0;
}

long syscall1(long num, ewokos_addr_t arg) {
	if(num == SYS_GET_SYS_STATE) {
		sys_state_t* st = (sys_state_t*)(unsigned long)arg;
		memset(st, 0, sizeof(*st));
		st->allocable_ram = 48 * MB;
		st->kernel_ram = 16 * MB;
		st->mem.free = 24 * MB;
		st->free_1k = 2 * MB;
		st->mem.kfree = 2 * MB;
		st->mem.shared = 4 * MB;
		st->dma_used = 1 * MB;
		st->kernel_usec = (uint64_t)(2ULL * 86400ULL + 3ULL * 3600ULL + 4ULL * 60ULL + 5ULL) * 1000000ULL;
		return 0;
	}
	return -1;
}

long syscall3(long num, ewokos_addr_t a, ewokos_addr_t b, ewokos_addr_t c) {
	if(num == SYS_PROC_GET_CMD) {
		int pid = (int)a;
		char* buf = (char*)(unsigned long)b;
		size_t len = (size_t)c;
		const char* cmd = "unknown";
		if(pid == 100) cmd = "sdfsd -b /";
		else if(pid == 200) cmd = "tmpfsd -m /tmp";
		else if(pid == 300) cmd = "devfsd";
		if(len > 0) {
			snprintf(buf, len, "%s", cmd);
			buf[len - 1] = 0;
		}
		return 0;
	}
	return -1;
}

static const mount_t shim_mounts[] = {
	{ .pid = 100, .org_node = 1, .org_name = "/", .desc = "rootfs" },
	{ .pid = 200, .org_node = 2, .org_name = "/tmp", .desc = "tmpfs" },
};

int vfs_get_mount_by_id(int id, mount_t* mount) {
	if(id < 0) return -1;
	if(id >= (int)(sizeof(shim_mounts) / sizeof(shim_mounts[0])))
		return FS_MOUNT_ITER_END;
	*mount = shim_mounts[id];
	return 0;
}

int vfs_get_by_name(const char* fname, fsinfo_t* info) {
	memset(info, 0, sizeof(*info));
	if(strcmp(fname, "/") == 0) {
		info->type = FS_TYPE_DIR; info->node = 1; info->mount_pid = 100;
		snprintf(info->name, sizeof(info->name), "/");
		return 0;
	}
	if(strcmp(fname, "/tmp") == 0) {
		info->type = FS_TYPE_DIR; info->node = 2; info->mount_pid = 200;
		snprintf(info->name, sizeof(info->name), "tmp");
		return 0;
	}
	return -1;
}

fsinfo_t* vfs_kids(fsinfo_t* info, uint32_t* num) {
	*num = 0;
	if(info->node == 1) { /* root: a(100), b(250), sub(dir) -> c(50) */
		fsinfo_t* kids = (fsinfo_t*)calloc(3, sizeof(fsinfo_t));
		kids[0].type = FS_TYPE_FILE; kids[0].mount_pid = 100; kids[0].stat.size = 100;
		snprintf(kids[0].name, sizeof(kids[0].name), "a");
		kids[1].type = FS_TYPE_FILE; kids[1].mount_pid = 100; kids[1].stat.size = 250;
		snprintf(kids[1].name, sizeof(kids[1].name), "b");
		kids[2].type = FS_TYPE_DIR; kids[2].mount_pid = 100; kids[2].node = 3;
		snprintf(kids[2].name, sizeof(kids[2].name), "sub");
		*num = 3;
		return kids;
	}
	if(info->node == 3) {
		fsinfo_t* kids = (fsinfo_t*)calloc(1, sizeof(fsinfo_t));
		kids[0].type = FS_TYPE_FILE; kids[0].mount_pid = 100; kids[0].stat.size = 50;
		snprintf(kids[0].name, sizeof(kids[0].name), "c");
		*num = 1;
		return kids;
	}
	if(info->node == 2) { /* /tmp: x(1000) */
		fsinfo_t* kids = (fsinfo_t*)calloc(1, sizeof(fsinfo_t));
		kids[0].type = FS_TYPE_FILE; kids[0].mount_pid = 200; kids[0].stat.size = 1000;
		snprintf(kids[0].name, sizeof(kids[0].name), "x");
		*num = 1;
		return kids;
	}
	return NULL;
}

static proto_t* shim_pf_init(proto_t* p) { memset(p, 0, sizeof(*p)); return p; }
static void shim_pf_clear(proto_t* p) { (void)p; }
static ProtoFactory shim_pf = { shim_pf_init, shim_pf_clear };
ProtoFactory* PF = &shim_pf;

int dev_cntl_by_pid(int pid, int cmd, proto_t* in, proto_t* out) {
	(void)cmd; (void)in; (void)out;
	return pid == 200 ? 0 : -1;
}
