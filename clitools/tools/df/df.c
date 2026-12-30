/* df - report file system usage (EwokOS VFS based).
   The EwokOS VFS exposes no total capacity; usage is measured by walking the
   mounted namespace and reported as Used bytes plus inode count. */
#include <clitools.h>
#include <unistd.h>
#include <ewoksys/syscall.h>
#include <ewoksys/vfs.h>
#include <ewoksys/fsinfo.h>
#include <sys/stat.h>

static const char* prog = "df";

static void usage(FILE* out) {
	fprintf(out, "Usage: df [OPTION]... [FILE]...\n");
	fprintf(out, "  -a, --all             include all mounts\n");
	fprintf(out, "  -h, --human-readable  print sizes in human readable format\n");
	fprintf(out, "  -k                    use 1024-byte blocks\n");
	fprintf(out, "  -m                    use 1048576-byte blocks\n");
	fprintf(out, "  -b                    use 1-byte blocks\n");
	fprintf(out, "  -i, --inodes          list inode information instead of block usage\n");
	fprintf(out, "  -T, --print-type      print file system type\n");
	fprintf(out, "  --total               produce a grand total\n");
	fprintf(out, "  -t, --type=TYPE       limit listing to file systems of type TYPE\n");
	fprintf(out, "      --help / --version\n");
}

typedef struct {
	unsigned long long bytes;
	unsigned long long inodes;
} Usage;

static void walk_usage(fsinfo_t* info, int32_t mount_pid, int depth, Usage* out) {
	if(info == NULL || out == NULL || depth > 64) return;
	out->inodes++;
	if(!FS_IS_TYPE(info->type, FS_TYPE_DIR)) {
		if(!FS_IS_TYPE(info->type, FS_TYPE_LINK) && !FS_IS_TYPE(info->type, FS_TYPE_PIPE))
			out->bytes += (unsigned long long)info->stat.size;
		return;
	}
	uint32_t num = 0;
	fsinfo_t* kids = vfs_kids(info, &num);
	if(kids == NULL) return;
	for(uint32_t i = 0; i < num; i++) {
		if((int32_t)kids[i].mount_pid != mount_pid) continue;
		walk_usage(&kids[i], mount_pid, depth + 1, out);
	}
	free(kids);
}

static void size_desc(unsigned long long bytes, char* ret, size_t len) {
	if(bytes == 0) { snprintf(ret, len, "0"); return; }
	const unsigned long long k = 1024, m = 1024ULL * 1024, g = 1024ULL * 1024 * 1024;
	if(bytes >= g) { unsigned long long v = bytes / g + (bytes % g ? 1 : 0); snprintf(ret, len, "%lluG", v); }
	else if(bytes >= m) { unsigned long long v = bytes / m + (bytes % m ? 1 : 0); snprintf(ret, len, "%lluM", v); }
	else { unsigned long long v = bytes / k + (bytes % k ? 1 : 0); snprintf(ret, len, "%lluK", v); }
}

static void get_cmd_name(char* cmd, char* out, size_t outlen) {
	char* p = cmd;
	while(*p) {
		if(*p == ' ') { *p = 0; break; }
		p++;
	}
	snprintf(out, outlen, "%s", cmd);
}

static char* norm_path(const char* p) {
	size_t n = strlen(p);
	while(n > 1 && p[n - 1] == '/') n--;
	return ct_xstrndup(p, n);
}

static int path_matches_mount(const char* path, const char* mnt) {
	size_t pl = strlen(path), ml = strlen(mnt);
	if(ml == 1 && mnt[0] == '/') return path[0] == '/';
	if(pl == ml) return strcmp(path, mnt) == 0;
	if(pl > ml && strncmp(path, mnt, ml) == 0 && path[ml] == '/') return 1;
	return 0;
}

typedef struct {
	int found;
	mount_t mnt;
	fsinfo_t root;
	Usage usage;
	char cmd[128];
	Usage total;
} DfItem;

static int collect_items(DfItem** items_out, int* count_out) {
	DfItem* items = NULL;
	int nitems = 0;
	for(int32_t i = 0; ; i++) {
		mount_t mnt;
		int32_t res = vfs_get_mount_by_id(i, &mnt);
		if(res == FS_MOUNT_ITER_END) break;
		if(res != 0) continue;
		fsinfo_t root;
		if(vfs_get_by_name(mnt.org_name, &root) != 0) continue;
		items = (DfItem*)ct_xrealloc(items, (size_t)(nitems + 1) * sizeof(DfItem));
		DfItem* it = &items[nitems];
		memset(it, 0, sizeof(*it));
		it->mnt = mnt;
		it->root = root;
		char cmd[128];
		memset(cmd, 0, sizeof(cmd));
		syscall3(SYS_PROC_GET_CMD, (ewokos_addr_t)mnt.pid, (ewokos_addr_t)cmd, 127);
		get_cmd_name(cmd, it->cmd, sizeof(it->cmd));
		if(it->cmd[0] == 0) snprintf(it->cmd, sizeof(it->cmd), "unknown");
		if(FS_IS_TYPE(root.type, FS_TYPE_DIR))
			walk_usage(&root, mnt.pid, 0, &it->usage);
		else it->usage.bytes = (unsigned long long)root.stat.size;
		nitems++;
	}
	*items_out = items;
	*count_out = nitems;
	return 0;
}

static void print_item(const DfItem* it, int human, int unit, int inodes_mode, int type_mode) {
	char used[32];
	if(inodes_mode) snprintf(used, sizeof(used), "%llu", it->usage.inodes);
	else if(human) size_desc(it->usage.bytes, used, sizeof(used));
	else if(unit <= 1) snprintf(used, sizeof(used), "%llu", it->usage.bytes);
	else snprintf(used, sizeof(used), "%llu", (it->usage.bytes + (unsigned long long)unit - 1) / (unsigned long long)unit);
	if(inodes_mode) {
		if(type_mode) printf("%-24s %-12s %10s  %s\n", it->cmd, it->mnt.desc, used, it->mnt.org_name);
		else printf("%-24s %10s  %s\n", it->cmd, used, it->mnt.org_name);
	}
	else {
		if(type_mode) printf("%-24s %-12s %8s %8llu  %s\n", it->cmd, it->mnt.desc, used, it->usage.inodes, it->mnt.org_name);
		else printf("%-24s %8s %8llu  %s\n", it->cmd, used, it->usage.inodes, it->mnt.org_name);
	}
}

int main(int argc, char** argv) {
	int all = 0, human = 0, unit = 1024, inodes_mode = 0, type_mode = 0, total_flag = 0;
	const char* type_filter = NULL;
	const char** paths = (const char**)ct_xcalloc((size_t)argc + 2, sizeof(char*));
	int npaths = 0;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) paths[npaths++] = argv[i];
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("df (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--all") == 0) { all = 1; continue; }
		if(strcmp(a, "--human-readable") == 0) { human = 1; continue; }
		if(strcmp(a, "--inodes") == 0) { inodes_mode = 1; continue; }
		if(strcmp(a, "--print-type") == 0) { type_mode = 1; continue; }
		if(strcmp(a, "--total") == 0) { total_flag = 1; continue; }
		if(strcmp(a, "--portability") == 0) continue;
		if(strncmp(a, "--type=", 7) == 0) { type_filter = a + 7; continue; }
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == 'a') all = 1;
				else if(c == 'h') human = 1;
				else if(c == 'k') unit = 1024;
				else if(c == 'm') unit = 1024 * 1024;
				else if(c == 'b') unit = 1;
				else if(c == 'i') inodes_mode = 1;
				else if(c == 'T') type_mode = 1;
				else if(c == 'P') { /* accepted */ }
				else if(c == 't') {
					const char* v;
					if(*p) { v = p; p += strlen(p); }
					else { if(++i >= argc) { usage(stderr); return 2; } v = argv[i]; }
					type_filter = v;
					break;
				}
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c); usage(stderr); return 2; }
			}
			continue;
		}
		paths[npaths++] = a;
	}
	DfItem* items = NULL;
	int nitems = 0;
	collect_items(&items, &nitems);
	int* show = (int*)ct_xcalloc((size_t)(nitems + 1), sizeof(int));
	int any_show = 0;
	Usage grand;
	memset(&grand, 0, sizeof(grand));
	if(npaths == 0) {
		for(i = 0; i < nitems; i++) {
			if(!all && !FS_IS_TYPE(items[i].root.type, FS_TYPE_DIR)) continue;
			if(type_filter && strcmp(type_filter, items[i].cmd) != 0 && strcmp(type_filter, items[i].mnt.desc) != 0) continue;
			show[i] = 1;
			any_show = 1;
			grand.bytes += items[i].usage.bytes;
			grand.inodes += items[i].usage.inodes;
		}
	}
	else {
		int status = 0;
		for(int p = 0; p < npaths; p++) {
			struct stat pst;
			if(stat(paths[p], &pst) != 0) {
				fprintf(stderr, "%s: %s: %s\n", prog, paths[p], strerror(errno));
				status = 1;
				continue;
			}
			char* np = norm_path(paths[p]);
			int best = -1;
			size_t bestlen = 0;
			for(i = 0; i < nitems; i++) {
				char* mn = norm_path(items[i].mnt.org_name);
				if(path_matches_mount(np, mn) && strlen(mn) >= bestlen) {
					best = i; bestlen = strlen(mn);
				}
				free(mn);
			}
			free(np);
			if(best < 0) {
				fprintf(stderr, "%s: %s: No such file or directory\n", prog, paths[p]);
				status = 1;
			}
			else show[best] = 1;
		}
		for(i = 0; i < nitems; i++) {
			if(show[i]) {
				any_show = 1;
				grand.bytes += items[i].usage.bytes;
				grand.inodes += items[i].usage.inodes;
			}
		}
		if(status) { free(show); free(items); free(paths); return status; }
	}
	if(inodes_mode) {
		if(type_mode) printf("%-24s %-12s %10s  %s\n", "Filesystem", "Type", "iused", "Mounted on");
		else printf("%-24s %10s  %s\n", "Filesystem", "iused", "Mounted on");
	}
	else {
		if(type_mode) printf("%-24s %-12s %8s %8s  %s\n", "Filesystem", "Type", "Used", "iused", "Mounted on");
		else printf("%-24s %8s %8s  %s\n", "Filesystem", "Used", "iused", "Mounted on");
	}
	for(i = 0; i < nitems; i++) {
		if(!show[i]) continue;
		print_item(&items[i], human, unit, inodes_mode, type_mode);
	}
	if(total_flag && any_show) {
		DfItem tot;
		memset(&tot, 0, sizeof(tot));
		tot.usage = grand;
		snprintf(tot.cmd, sizeof(tot.cmd), "total");
		snprintf(tot.mnt.org_name, sizeof(tot.mnt.org_name), "-");
		snprintf(tot.mnt.desc, sizeof(tot.mnt.desc), "-");
		print_item(&tot, human, unit, inodes_mode, type_mode);
	}
	free(show);
	free(items);
	free(paths);
	return 0;
}
