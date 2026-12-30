/* which - locate a command in PATH.
   Supports -a (all matches) and -s (silent). */
#include <clitools.h>
#include <unistd.h>
#include <sys/stat.h>

static const char* prog = "which";

static void usage(FILE* out) {
	fprintf(out, "Usage: which [options] [--] COMMAND [...]\n");
	fprintf(out, "  -a, --all      print all matching pathnames of each COMMAND\n");
	fprintf(out, "  -s, --silent   do not print anything, just return status\n");
	fprintf(out, "      --help / --version\n");
}

static int is_executable(const char* path) {
	struct stat st;
	if(stat(path, &st) != 0) return 0;
	if(S_ISDIR(st.st_mode)) return 0;
	errno = 0;
	if(access(path, X_OK) == 0) return 1;
	if(errno == ENOSYS || errno == EOPNOTSUPP) {
		return (st.st_mode & 0111) != 0;
	}
	return 0;
}

static int search_path(const char* name, int all, int silent, char** seen, int* nseen) {
	const char* path = getenv("PATH");
	if(path == NULL || path[0] == 0) path = "/bin:/sbin";
	CtBuf cand;
	ct_buf_init(&cand);
	int found = 0;
	const char* p = path;
	for(;;) {
		const char* end = strchr(p, ':');
		size_t n = end ? (size_t)(end - p) : strlen(p);
		cand.len = 0;
		cand.data[0] = 0;
		if(n == 0) ct_buf_addc(&cand, '.');
		else ct_buf_addn(&cand, p, n);
		ct_buf_addc(&cand, '/');
		ct_buf_add(&cand, name);
		if(is_executable(cand.data)) {
			int dup = 0, i;
			for(i = 0; i < *nseen; i++)
				if(strcmp(seen[i], cand.data) == 0) { dup = 1; break; }
			if(!dup) {
				seen[*nseen] = ct_xstrdup(cand.data);
				(*nseen)++;
				found = 1;
				if(!silent) printf("%s\n", cand.data);
				if(!all) break;
			}
		}
		if(end == NULL) break;
		p = end + 1;
	}
	ct_buf_free(&cand);
	return found;
}

int main(int argc, char** argv) {
	int all = 0, silent = 0;
	int i, argstart = 1;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) { argstart = i + 1; break; }
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("which (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--all") == 0) { all = 1; continue; }
		if(strcmp(a, "--silent") == 0) { silent = 1; continue; }
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				if(*p == 'a') all = 1;
				else if(*p == 's') silent = 1;
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, *p); usage(stderr); return 2; }
				p++;
			}
			continue;
		}
		argstart = i;
		break;
	}
	if(argstart >= argc) {
		usage(stderr);
		return 2;
	}
	int status = 0;
	for(i = argstart; i < argc; i++) {
		const char* name = argv[i];
		int found = 0;
		if(strchr(name, '/') != NULL) {
			if(is_executable(name)) {
				found = 1;
				if(!silent) printf("%s\n", name);
			}
		}
		else {
			char** seen = (char**)ct_xcalloc((size_t)argc + 4, sizeof(char*));
			int nseen = 0;
			found = search_path(name, all, silent, seen, &nseen);
			for(int j = 0; j < nseen; j++) free(seen[j]);
			free(seen);
		}
		if(!found) status = 1;
	}
	return status;
}
