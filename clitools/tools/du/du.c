/* du - estimate file space usage.
   Uses stat() st_size (EwokOS VFS does not expose allocation blocks). */
#include <clitools.h>
#include <unistd.h>
#include <sys/stat.h>
#include <dirent.h>
#include <ctype.h>

static const char* prog = "du";

static void usage(FILE* out) {
	fprintf(out, "Usage: du [OPTION]... [FILE]...\n");
	fprintf(out, "  -a, --all             write counts for all files, not just directories\n");
	fprintf(out, "  -h, --human-readable  print sizes in human readable format\n");
	fprintf(out, "  -b, --bytes           equivalent to --apparent-size --block-size=1\n");
	fprintf(out, "  -k                    equivalent to --block-size=1024\n");
	fprintf(out, "  -m                    equivalent to --block-size=1048576\n");
	fprintf(out, "  -s, --summarize       display only a total for each argument\n");
	fprintf(out, "  -c, --total           produce a grand total\n");
	fprintf(out, "  -d, --max-depth=N     print the total for a directory only if it is N or less levels deep\n");
	fprintf(out, "  -B, --block-size=SIZE scale sizes by SIZE before printing them\n");
	fprintf(out, "  -x, --one-file-system skip directories on different file systems\n");
	fprintf(out, "      --apparent-size   print apparent sizes (default on EwokOS)\n");
	fprintf(out, "      --exclude=PATTERN exclude files matching PATTERN\n");
	fprintf(out, "      --help / --version\n");
}

typedef struct {
	int all, human, summarize, total, bytes, one_fs, have_max_depth;
	int max_depth;
	unsigned long long block_size;
	const char* exclude;
	int status;
} Opts;

static int wildmatch(const char* p, const char* s) {
	if(*p == 0) return *s == 0;
	if(*p == '*') {
		while(*p == '*') p++;
		if(!*p) return 1;
		while(*s) {
			if(wildmatch(p, s)) return 1;
			s++;
		}
		return wildmatch(p, s);
	}
	if(*s == 0) return 0;
	if(*p == '?' || *p == *s) return wildmatch(p + 1, s + 1);
	return 0;
}

static int parse_size(const char* s, unsigned long long* out) {
	char* endp;
	errno = 0;
	unsigned long long v = strtoull(s, &endp, 10);
	if(endp == s) return -1;
	unsigned long long mult = 1;
	if(*endp) {
		if(strcmp(endp, "K") == 0 || strcmp(endp, "k") == 0) mult = 1024ULL;
		else if(strcmp(endp, "KB") == 0 || strcmp(endp, "kB") == 0) mult = 1000ULL;
		else if(strcmp(endp, "M") == 0) mult = 1024ULL * 1024ULL;
		else if(strcmp(endp, "MB") == 0) mult = 1000000ULL;
		else if(strcmp(endp, "G") == 0) mult = 1024ULL * 1024ULL * 1024ULL;
		else if(strcmp(endp, "GB") == 0) mult = 1000000000ULL;
		else if(strcmp(endp, "T") == 0) mult = 1024ULL * 1024ULL * 1024ULL * 1024ULL;
		else return -1;
	}
	*out = v * mult;
	return 0;
}

static void human_size(unsigned long long bytes, char* out, size_t outsz) {
	static const char units[] = "BKMGTPE";
	if(bytes < 1024) {
		snprintf(out, outsz, "%llu", bytes);
		return;
	}
	double v = (double)bytes;
	int u = 0;
	while(v >= 1024.0 && u < 6) { v /= 1024.0; u++; }
	snprintf(out, outsz, "%.1f%c", v, units[u]);
}

static void print_count(const Opts* o, unsigned long long bytes, const char* path) {
	char num[64];
	if(o->human) human_size(bytes, num, sizeof(num));
	else if(o->bytes) snprintf(num, sizeof(num), "%llu", bytes);
	else {
		unsigned long long bs = o->block_size ? o->block_size : 1024ULL;
		unsigned long long blocks = bytes == 0 ? 0 : (bytes + bs - 1) / bs;
		snprintf(num, sizeof(num), "%llu", blocks);
	}
	printf("%s\t%s\n", num, path);
}

static int name_cmp(const void* a, const void* b) {
	const char* sa = *(const char* const*)a;
	const char* sb = *(const char* const*)b;
	return strcmp(sa, sb);
}

static char* join_path(const char* dir, const char* name) {
	CtBuf b;
	ct_buf_init(&b);
	ct_buf_add(&b, dir);
	size_t n = strlen(dir);
	if(n == 0 || dir[n - 1] != '/') ct_buf_addc(&b, '/');
	ct_buf_add(&b, name);
	return b.data;
}

static unsigned long long walk(const char* path, int depth, int is_arg, const Opts* o, dev_t rootdev) {
	struct stat st;
	if(stat(path, &st) != 0) {
		fprintf(stderr, "%s: cannot access '%s': %s\n", prog, path, strerror(errno));
		((Opts*)o)->status = 1;
		return 0;
	}
	unsigned long long self = st.st_size > 0 ? (unsigned long long)st.st_size : 0;
	if(S_ISDIR(st.st_mode)) {
		unsigned long long total = self;
		DIR* d = opendir(path);
		if(d != NULL) {
			char** names = NULL;
			int nnames = 0;
			struct dirent* de;
			while((de = readdir(d)) != NULL) {
				if(strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
				if(o->exclude && wildmatch(o->exclude, de->d_name)) continue;
				names = (char**)ct_xrealloc(names, (size_t)(nnames + 1) * sizeof(char*));
				names[nnames++] = ct_xstrdup(de->d_name);
			}
			closedir(d);
			qsort(names, (size_t)nnames, sizeof(char*), name_cmp);
			int i;
			for(i = 0; i < nnames; i++) {
				char* child = join_path(path, names[i]);
				if(!o->one_fs) {
					total += walk(child, depth + 1, 0, o, rootdev);
				}
				else {
					struct stat cst;
					if(stat(child, &cst) == 0 && (cst.st_dev == rootdev || !S_ISDIR(cst.st_mode)))
						total += walk(child, depth + 1, 0, o, rootdev);
				}
				free(child);
				free(names[i]);
			}
			free(names);
		}
		else {
			fprintf(stderr, "%s: cannot read directory '%s': %s\n", prog, path, strerror(errno));
			((Opts*)o)->status = 1;
		}
		int print = 1;
		if(o->summarize && depth != 0) print = 0;
		if(o->have_max_depth && depth > o->max_depth) print = 0;
		if(print) print_count(o, total, path);
		return total;
	}
	/* non-directory */
	if(o->all) {
		int print = 1;
		if(o->summarize && depth != 0) print = 0;
		if(o->have_max_depth && depth > o->max_depth) print = 0;
		if(print) print_count(o, self, path);
	}
	else if(is_arg) {
		if(!o->have_max_depth || depth <= o->max_depth)
			if(!(o->summarize && depth != 0)) print_count(o, self, path);
	}
	return self;
}

int main(int argc, char** argv) {
	Opts o;
	memset(&o, 0, sizeof(o));
	o.block_size = 1024;
	int i;
	const char** files = (const char**)ct_xcalloc((size_t)argc + 2, sizeof(char*));
	int nfiles = 0;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) files[nfiles++] = argv[i];
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("du (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--all") == 0) { o.all = 1; continue; }
		if(strcmp(a, "--human-readable") == 0) { o.human = 1; continue; }
		if(strcmp(a, "--bytes") == 0) { o.bytes = 1; o.block_size = 1; continue; }
		if(strcmp(a, "--summarize") == 0) { o.summarize = 1; continue; }
		if(strcmp(a, "--total") == 0) { o.total = 1; continue; }
		if(strcmp(a, "--one-file-system") == 0) { o.one_fs = 1; continue; }
		if(strcmp(a, "--apparent-size") == 0) continue;
		if(strncmp(a, "--max-depth=", 12) == 0) {
			o.have_max_depth = 1;
			o.max_depth = atoi(a + 12);
			continue;
		}
		if(strncmp(a, "--block-size=", 13) == 0) {
			if(parse_size(a + 13, &o.block_size) != 0) {
				fprintf(stderr, "%s: invalid block size '%s'\n", prog, a + 13);
				return 1;
			}
			continue;
		}
		if(strncmp(a, "--exclude=", 10) == 0) { o.exclude = a + 10; continue; }
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == 'a') o.all = 1;
				else if(c == 'h') o.human = 1;
				else if(c == 'b') { o.bytes = 1; o.block_size = 1; }
				else if(c == 'k') o.block_size = 1024;
				else if(c == 'm') o.block_size = 1048576;
				else if(c == 's') o.summarize = 1;
				else if(c == 'c') o.total = 1;
				else if(c == 'x') o.one_fs = 1;
				else if(c == 'L' || c == 'P' || c == 'H') { /* no symlinks on EwokOS */ }
				else if(c == 'd' || c == 'B') {
					const char* v;
					if(*p) { v = p; p += strlen(p); }
					else { if(++i >= argc) { usage(stderr); return 2; } v = argv[i]; }
					if(c == 'd') { o.have_max_depth = 1; o.max_depth = atoi(v); }
					else if(parse_size(v, &o.block_size) != 0) {
						fprintf(stderr, "%s: invalid block size '%s'\n", prog, v);
						return 1;
					}
					break;
				}
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c); usage(stderr); return 2; }
			}
			continue;
		}
		files[nfiles++] = a;
	}
	if(nfiles == 0) files[nfiles++] = ".";
	unsigned long long grand = 0;
	for(i = 0; i < nfiles; i++) {
		struct stat st;
		dev_t rootdev = 0;
		if(stat(files[i], &st) == 0) rootdev = st.st_dev;
		grand += walk(files[i], 0, 1, &o, rootdev);
	}
	if(o.total) print_count(&o, grand, "total");
	free(files);
	return o.status ? 1 : 0;
}
