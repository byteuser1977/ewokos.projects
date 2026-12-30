/* mount - list mounted file systems (EwokOS VFS mount table). */
#include <clitools.h>
#include <unistd.h>
#include <ewoksys/syscall.h>
#include <ewoksys/vfs.h>

static const char* prog = "mount";

static void usage(FILE* out) {
	fprintf(out, "Usage: mount [-t TYPE]\n");
	fprintf(out, "List mounted file systems in the EwokOS VFS namespace.\n");
	fprintf(out, "  -t, --type=TYPE   limit listing to file systems of TYPE\n");
	fprintf(out, "      --help / --version\n");
}

static void cmd_short(char* cmd, char* out, size_t outlen) {
	char* p = cmd;
	while(*p) {
		if(*p == ' ') { *p = 0; break; }
		p++;
	}
	snprintf(out, outlen, "%s", cmd);
}

int main(int argc, char** argv) {
	const char* type_filter = NULL;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("mount (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "-t") == 0 || strcmp(a, "--type") == 0) {
			if(++i >= argc) { usage(stderr); return 2; }
			type_filter = argv[i];
			continue;
		}
		if(strncmp(a, "--type=", 7) == 0) { type_filter = a + 7; continue; }
		if(strncmp(a, "-t", 2) == 0 && a[2]) { type_filter = a + 2; continue; }
		if(strcmp(a, "-l") == 0 || strcmp(a, "--show-labels") == 0) continue;
		fprintf(stderr, "%s: mounting filesystems is not supported by this tool (use a device daemon); unexpected operand '%s'\n", prog, a);
		return 2;
	}
	int shown = 0;
	for(int32_t idx = 0; ; idx++) {
		mount_t mnt;
		int32_t res = vfs_get_mount_by_id(idx, &mnt);
		if(res == FS_MOUNT_ITER_END) break;
		if(res != 0) continue;
		char cmd[128];
		memset(cmd, 0, sizeof(cmd));
		syscall3(SYS_PROC_GET_CMD, (ewokos_addr_t)mnt.pid, (ewokos_addr_t)cmd, 127);
		char shortcmd[128];
		cmd_short(cmd, shortcmd, sizeof(shortcmd));
		if(shortcmd[0] == 0) snprintf(shortcmd, sizeof(shortcmd), "unknown");
		if(type_filter != NULL &&
			strcmp(type_filter, shortcmd) != 0 && strcmp(type_filter, mnt.desc) != 0)
			continue;
		printf("%-24s %-6d %s (%s)\n", mnt.org_name, mnt.pid, shortcmd, mnt.desc);
		shown++;
	}
	(void)shown;
	return 0;
}
