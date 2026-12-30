/* ln - make links between files.
   EwokOS VFS has no symbolic or hard links (symlink()/link() return ENOSYS).
   On such systems this implementation falls back to copying regular files so
   the command remains usable; on POSIX hosts it uses the real link calls. */
#include <clitools.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <limits.h>

static const char* prog = "ln";

static void usage(FILE* out) {
	fprintf(out, "Usage: ln [OPTION]... [-T] TARGET LINK_NAME\n");
	fprintf(out, "       ln [OPTION]... TARGET... DIRECTORY\n");
	fprintf(out, "       ln [OPTION]... -t DIRECTORY TARGET...\n");
	fprintf(out, "  -s, --symbolic        make symbolic links (copy fallback when unsupported)\n");
	fprintf(out, "  -f, --force           remove existing destination files\n");
	fprintf(out, "  -v, --verbose         print name of each created link\n");
	fprintf(out, "  -n, --no-dereference  treat LINK_NAME as a normal file if it is a directory link\n");
	fprintf(out, "  -T, --no-target-directory  treat LINK_NAME as a normal file\n");
	fprintf(out, "  -t, --target-directory=DIRECTORY  specify the DIRECTORY\n");
	fprintf(out, "  -r, --relative        create symbolic links relative to link location\n");
	fprintf(out, "      --help / --version\n");
}

static const char* base_name(const char* p) {
	if(!p || !*p) return p ? p : "";
	size_t n = strlen(p);
	while(n > 1 && p[n - 1] == '/') n--;
	if(n == 1 && p[0] == '/') return "/";
	size_t i = n;
	while(i > 0 && p[i - 1] != '/') i--;
	return p + i;
}

static char* dir_name(const char* p) {
	const char* b = base_name(p);
	if(b == p) return ct_xstrdup(".");
	if(b == p + 1 && p[0] == '/') return ct_xstrdup("/");
	size_t n = (size_t)(b - p);
	while(n > 1 && p[n - 1] == '/') n--;
	return ct_xstrndup(p, n);
}

static char* join_path(const char* a, const char* b) {
	CtBuf out;
	ct_buf_init(&out);
	ct_buf_add(&out, a);
	size_t n = strlen(a);
	if(n == 0 || a[n - 1] != '/') ct_buf_addc(&out, '/');
	ct_buf_add(&out, b);
	return out.data;
}

/* Normalize an absolute path removing . and .. components. */
static char* path_normalize(const char* path) {
	char* tmp = ct_xstrdup(path);
	char** parts = (char**)ct_xcalloc(strlen(path) + 2, sizeof(char*));
	int n = 0;
	char* p = tmp;
	while(*p) {
		while(*p == '/') p++;
		if(!*p) break;
		char* s = p;
		while(*p && *p != '/') p++;
		if(*p) *p++ = 0;
		if(strcmp(s, ".") == 0) continue;
		if(strcmp(s, "..") == 0) {
			if(n > 0) n--;
			continue;
		}
		parts[n++] = s;
	}
	CtBuf out;
	ct_buf_init(&out);
	if(n == 0) ct_buf_addc(&out, '/');
	for(int i = 0; i < n; i++) {
		ct_buf_addc(&out, '/');
		ct_buf_add(&out, parts[i]);
	}
	free(parts);
	free(tmp);
	return out.data;
}

static char* absolute_path(const char* path) {
	if(path[0] == '/') return path_normalize(path);
	char cwd[PATH_MAX];
	if(getcwd(cwd, sizeof(cwd)) == NULL) return ct_xstrdup(path);
	CtBuf b; ct_buf_init(&b);
	ct_buf_add(&b, cwd);
	ct_buf_addc(&b, '/');
	ct_buf_add(&b, path);
	char* norm = path_normalize(b.data);
	ct_buf_free(&b);
	return norm;
}

static char* relative_path(const char* target, const char* linkpath) {
	char* at = absolute_path(target);
	char* al = absolute_path(linkpath);
	char* ld = dir_name(al);
	/* split both */
	char* tcopy = ct_xstrdup(at);
	char* lcopy = ct_xstrdup(ld);
	char** tparts = (char**)ct_xcalloc(strlen(tcopy) + 2, sizeof(char*));
	char** lparts = (char**)ct_xcalloc(strlen(lcopy) + 2, sizeof(char*));
	int tn = 0, ln = 0;
	char* p;
	p = tcopy;
	while(*p) {
		while(*p == '/') p++;
		if(!*p) break;
		char* s = p;
		while(*p && *p != '/') p++;
		if(*p) *p++ = 0;
		tparts[tn++] = s;
	}
	p = lcopy;
	while(*p) {
		while(*p == '/') p++;
		if(!*p) break;
		char* s = p;
		while(*p && *p != '/') p++;
		if(*p) *p++ = 0;
		lparts[ln++] = s;
	}
	int common = 0;
	while(common < tn && common < ln && strcmp(tparts[common], lparts[common]) == 0) common++;
	CtBuf out;
	ct_buf_init(&out);
	int up = ln - common;
	for(int i = 0; i < up; i++) {
		ct_buf_add(&out, "../");
	}
	for(int i = common; i < tn; i++) {
		ct_buf_add(&out, tparts[i]);
		if(i + 1 < tn) ct_buf_addc(&out, '/');
	}
	if(out.len == 0) ct_buf_addc(&out, '.');
	free(tparts); free(lparts); free(tcopy); free(lcopy);
	free(at); free(al); free(ld);
	return out.data;
}

static int copy_file(const char* src, const char* dst, int force) {
	struct stat sst;
	if(stat(src, &sst) != 0) {
		fprintf(stderr, "%s: cannot stat '%s': %s\n", prog, src, strerror(errno));
		return -1;
	}
	if(S_ISDIR(sst.st_mode)) {
		fprintf(stderr, "%s: cannot create link to directory '%s' on EwokOS (no link support)\n", prog, src);
		return -1;
	}
	if(strcmp(src, dst) == 0) {
		fprintf(stderr, "%s: '%s' and '%s' are the same file\n", prog, src, dst);
		return -1;
	}
	if(!force) {
		struct stat dstst;
		if(stat(dst, &dstst) == 0) {
			fprintf(stderr, "%s: failed to create link '%s': File exists\n", prog, dst);
			return -1;
		}
	}
	else {
		struct stat dstst;
		if(stat(dst, &dstst) == 0 && S_ISDIR(dstst.st_mode)) {
			fprintf(stderr, "%s: cannot overwrite directory '%s'\n", prog, dst);
			return -1;
		}
		if(access(dst, F_OK) == 0) unlink(dst);
	}
	int in = open(src, O_RDONLY);
	if(in < 0) {
		fprintf(stderr, "%s: cannot open '%s': %s\n", prog, src, strerror(errno));
		return -1;
	}
	int out = open(dst, O_WRONLY | O_CREAT | O_TRUNC, 0644);
	if(out < 0) {
		fprintf(stderr, "%s: cannot create '%s': %s\n", prog, dst, strerror(errno));
		close(in);
		return -1;
	}
	char buf[8192];
	int rc = 0;
	for(;;) {
		ssize_t n = read(in, buf, sizeof(buf));
		if(n < 0) { rc = -1; break; }
		if(n == 0) break;
		ssize_t off = 0;
		while(off < n) {
			ssize_t w = write(out, buf + off, (size_t)(n - off));
			if(w <= 0) { rc = -1; break; }
			off += w;
		}
		if(rc != 0) break;
	}
	close(in);
	close(out);
	if(rc != 0) {
		fprintf(stderr, "%s: error copying data for '%s': %s\n", prog, dst, strerror(errno));
		unlink(dst);
		return -1;
	}
	return 0;
}

static int is_link_unsupported(void) {
	return errno == ENOSYS || errno == EOPNOTSUPP || errno == ENOTSUP;
}

static int same_file(const char* a, const char* b) {
	struct stat sa, sb;
	if(stat(a, &sa) != 0 || lstat(b, &sb) != 0) return 0;
	return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino && sa.st_ino != 0;
}

static int make_link(const char* target, const char* linkpath, int symbolic, int force) {
	int rc;
	if(force) {
		struct stat dstst;
		if(stat(linkpath, &dstst) == 0) {
			if(same_file(target, linkpath)) {
				fprintf(stderr, "%s: '%s' and '%s' are the same file\n", prog, target, linkpath);
				return -1;
			}
			if(S_ISDIR(dstst.st_mode)) {
				fprintf(stderr, "%s: cannot overwrite directory '%s'\n", prog, linkpath);
				return -1;
			}
			unlink(linkpath);
		}
	}
	if(symbolic) {
		errno = 0;
		rc = symlink(target, linkpath);
		if(rc != 0 && is_link_unsupported()) {
			/* fallback: copy target relative to link directory */
			char* srcpath;
			if(target[0] == '/') srcpath = ct_xstrdup(target);
			else {
				char* ld = dir_name(linkpath);
				srcpath = join_path(ld, target);
				free(ld);
			}
			int r = copy_file(srcpath, linkpath, force);
			free(srcpath);
			return r;
		}
	}
	else {
		errno = 0;
		rc = link(target, linkpath);
		if(rc != 0 && is_link_unsupported()) {
			return copy_file(target, linkpath, force);
		}
	}
	if(rc != 0) {
		fprintf(stderr, "%s: failed to create %s link '%s' => '%s': %s\n",
			prog, symbolic ? "symbolic" : "hard", linkpath, target, strerror(errno));
		return -1;
	}
	return 0;
}

int main(int argc, char** argv) {
	int symbolic = 0, force = 0, verbose = 0, no_deref = 0, no_target_dir = 0, relative = 0;
	const char* target_dir = NULL;
	const char** ops = (const char**)ct_xcalloc((size_t)argc + 1, sizeof(char*));
	int nops = 0;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) ops[nops++] = argv[i];
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("ln (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--symbolic") == 0) { symbolic = 1; continue; }
		if(strcmp(a, "--force") == 0) { force = 1; continue; }
		if(strcmp(a, "--verbose") == 0) { verbose = 1; continue; }
		if(strcmp(a, "--no-dereference") == 0) { no_deref = 1; continue; }
		if(strcmp(a, "--no-target-directory") == 0) { no_target_dir = 1; continue; }
		if(strcmp(a, "--relative") == 0) { relative = 1; continue; }
		if(strncmp(a, "--target-directory=", 19) == 0) { target_dir = a + 19; continue; }
		if(strcmp(a, "--target-directory") == 0) {
			if(++i >= argc) { usage(stderr); return 2; }
			target_dir = argv[i];
			continue;
		}
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			int need_arg = 0;
			while(*p) {
				char c = *p++;
				if(c == 's') symbolic = 1;
				else if(c == 'f') force = 1;
				else if(c == 'v') verbose = 1;
				else if(c == 'n') no_deref = 1;
				else if(c == 'T') no_target_dir = 1;
				else if(c == 'r') relative = 1;
				else if(c == 'i') { /* interactive accepted, treated as force */ force = 1; }
				else if(c == 't') {
					if(*p) { target_dir = p; p += strlen(p); }
					else { if(++i >= argc) { usage(stderr); return 2; } target_dir = argv[i]; }
					break;
				}
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c); usage(stderr); return 2; }
			}
			(void)need_arg;
			continue;
		}
		ops[nops++] = a;
	}
	(void)no_deref;
	if(target_dir != NULL) {
		struct stat dst;
		if(stat(target_dir, &dst) != 0 || !S_ISDIR(dst.st_mode)) {
			fprintf(stderr, "%s: target directory '%s' is not a directory\n", prog, target_dir);
			return 1;
		}
		if(nops == 0) { usage(stderr); return 2; }
		int status = 0;
		for(i = 0; i < nops; i++) {
			char* linkpath = join_path(target_dir, base_name(ops[i]));
			char* tgt = relative && symbolic ? relative_path(ops[i], linkpath) : ct_xstrdup(ops[i]);
			if(make_link(tgt, linkpath, symbolic, force) != 0) status = 1;
			else if(verbose) printf("'%s' -> '%s'\n", linkpath, tgt);
			free(tgt); free(linkpath);
		}
		free(ops);
		return status;
	}
	if(nops == 0) { usage(stderr); free(ops); return 2; }
	if(nops == 1) {
		char* linkpath = ct_xstrdup(base_name(ops[0]));
		char* tgt = relative && symbolic ? relative_path(ops[0], linkpath) : ct_xstrdup(ops[0]);
		int rc = make_link(tgt, linkpath, symbolic, force);
		if(rc == 0 && verbose) printf("'%s' -> '%s'\n", linkpath, tgt);
		free(tgt); free(linkpath); free(ops);
		return rc == 0 ? 0 : 1;
	}
	/* two or more operands: last is link name or directory */
	const char* last = ops[nops - 1];
	struct stat lst;
	int last_is_dir = (stat(last, &lst) == 0 && S_ISDIR(lst.st_mode)) && !no_target_dir;
	if(nops == 2 && !last_is_dir) {
		char* tgt = relative && symbolic ? relative_path(ops[0], ops[1]) : ct_xstrdup(ops[0]);
		int rc = make_link(tgt, ops[1], symbolic, force);
		if(rc == 0 && verbose) printf("'%s' -> '%s'\n", ops[1], tgt);
		free(tgt); free(ops);
		return rc == 0 ? 0 : 1;
	}
	if(!last_is_dir) {
		fprintf(stderr, "%s: target '%s' is not a directory\n", prog, last);
		free(ops);
		return 1;
	}
	int status = 0;
	for(i = 0; i < nops - 1; i++) {
		char* linkpath = join_path(last, base_name(ops[i]));
		char* tgt = relative && symbolic ? relative_path(ops[i], linkpath) : ct_xstrdup(ops[i]);
		if(make_link(tgt, linkpath, symbolic, force) != 0) status = 1;
		else if(verbose) printf("'%s' -> '%s'\n", linkpath, tgt);
		free(tgt); free(linkpath);
	}
	free(ops);
	return status;
}
