/* umount - unmount file systems via the owning EwokOS device daemon. */
#include <clitools.h>
#include <unistd.h>
#include <ewoksys/vfs.h>
#include <ewoksys/vdevice.h>
#include <ewoksys/ipc.h>

static const char* prog = "umount";

static void usage(FILE* out) {
	fprintf(out, "Usage: umount [-l] [-f] MOUNTPOINT...\n");
	fprintf(out, "  -l, --lazy    lazy unmount (accepted; immediate detach)\n");
	fprintf(out, "  -f, --force   force unmount (accepted)\n");
	fprintf(out, "      --help / --version\n");
}

static char* norm_path(const char* p) {
	size_t n = strlen(p);
	while(n > 1 && p[n - 1] == '/') n--;
	return ct_xstrndup(p, n);
}

static int umount_one(const char* path) {
	char* target = norm_path(path);
	int found = 0;
	int rc = 1;
	for(int32_t i = 0; ; i++) {
		mount_t mnt;
		int32_t res = vfs_get_mount_by_id(i, &mnt);
		if(res == FS_MOUNT_ITER_END) break;
		if(res != 0) continue;
		char* mn = norm_path(mnt.org_name);
		int match = (strcmp(mn, target) == 0);
		free(mn);
		if(!match) continue;
		found = 1;
		proto_t out;
		PF->init(&out);
		res = dev_cntl_by_pid(mnt.pid, DEV_CMD_UMOUNT, NULL, &out);
		PF->clear(&out);
		if(res == 0) {
			printf("%s: unmounted\n", path);
			rc = 0;
		}
		else {
			fprintf(stderr, "%s: %s: busy or daemon not responding\n", prog, path);
			rc = 1;
		}
		break;
	}
	if(!found) {
		fprintf(stderr, "%s: %s: not mounted\n", prog, path);
		rc = 1;
	}
	free(target);
	return rc;
}

int main(int argc, char** argv) {
	const char** paths = (const char**)ct_xcalloc((size_t)argc + 2, sizeof(char*));
	int npaths = 0;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) paths[npaths++] = argv[i];
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); free(paths); return 0; }
		if(strcmp(a, "--version") == 0) { printf("umount (EwokOS clitools) 1.0\n"); free(paths); return 0; }
		if(strcmp(a, "--lazy") == 0 || strcmp(a, "--force") == 0) continue;
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				if(*p == 'l' || *p == 'f') { /* accepted */ }
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, *p); usage(stderr); free(paths); return 2; }
				p++;
			}
			continue;
		}
		paths[npaths++] = a;
	}
	if(npaths == 0) { usage(stderr); free(paths); return 2; }
	int status = 0;
	for(i = 0; i < npaths; i++) {
		if(umount_one(paths[i]) != 0) status = 1;
	}
	free(paths);
	return status;
}
