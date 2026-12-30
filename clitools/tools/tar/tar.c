/* tar - archive utility (ustar + GNU LongLink subset, optional gzip via -z). */
#include <clitools.h>
#include <ct_zlib.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <dirent.h>
#include <time.h>
#include <limits.h>

static const char* prog = "tar";

static void usage(FILE* out) {
	fprintf(out, "Usage: tar [OPTION...] [FILE]...\n");
	fprintf(out, "  -c, --create      create a new archive\n");
	fprintf(out, "  -x, --extract     extract files from an archive\n");
	fprintf(out, "  -t, --list        list the contents of an archive\n");
	fprintf(out, "  -f, --file=ARCHIVE use archive file or device ARCHIVE\n");
	fprintf(out, "  -z, --gzip        filter the archive through gzip\n");
	fprintf(out, "  -v, --verbose     verbosely list files processed\n");
	fprintf(out, "  -C, --directory=DIR change to directory DIR\n");
	fprintf(out, "      --strip-components=NUMBER  strip NUMBER leading components on extraction\n");
	fprintf(out, "      --exclude=PATTERN exclude files matching PATTERN\n");
	fprintf(out, "      --help / --version\n");
}

typedef struct {
	char name[100];
	char mode[8];
	char uid[8];
	char gid[8];
	char size[12];
	char mtime[12];
	char chksum[8];
	char typeflag;
	char linkname[100];
	char magic[6];
	char version[2];
	char uname[32];
	char gname[32];
	char devmajor[8];
	char devminor[8];
	char prefix[155];
	char pad[12];
} TarHeader;

typedef struct {
	int create, extract, list, gzip, verbose;
	int strip_components;
	const char* archive;
	const char* chdir_dir;
	char** excludes;
	int nexcludes;
	char** members;
	int nmembers;
} TarOpts;

static char* base_name(const char* p) {
	if(!p || !*p) return (char*)"";
	size_t n = strlen(p);
	while(n > 1 && p[n - 1] == '/') n--;
	size_t i = n;
	while(i > 0 && p[i - 1] != '/') i--;
	size_t len = n - i;
	char* r = (char*)ct_xmalloc(len + 1);
	memcpy(r, p + i, len);
	r[len] = 0;
	return r;
}

static char* dir_name_copy(const char* p) {
	const char* b = p + strlen(p);
	while(b > p && b[-1] != '/') b--;
	if(b == p) return ct_xstrdup(".");
	if(b - p == 1) return ct_xstrdup("/");
	return ct_xstrndup(p, (size_t)(b - p - 1));
}

static char* join_path(const char* a, const char* b) {
	CtBuf r;
	ct_buf_init(&r);
	ct_buf_add(&r, a);
	if(r.len == 0 || r.data[r.len - 1] != '/') ct_buf_addc(&r, '/');
	ct_buf_add(&r, b);
	return r.data;
}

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

static int is_excluded(const TarOpts* o, const char* arcname) {
	int i;
	if(o->nexcludes == 0) return 0;
	char* base = base_name(arcname);
	for(i = 0; i < o->nexcludes; i++) {
		if(wildmatch(o->excludes[i], arcname) || wildmatch(o->excludes[i], base)) {
			free(base);
			return 1;
		}
	}
	free(base);
	return 0;
}

static void put_octal(char* field, size_t width, unsigned long long v) {
	/* width includes trailing NUL */
	char tmp[32];
	snprintf(tmp, sizeof(tmp), "%llo", v);
	size_t n = strlen(tmp);
	if(n > width - 1) n = width - 1;
	memset(field, '0', width - 1);
	memcpy(field + (width - 1 - n), tmp, n);
	field[width - 1] = 0;
}

static unsigned long long get_octal(const char* field, size_t width) {
	unsigned long long v = 0;
	size_t i = 0;
	while(i < width && (field[i] == ' ' || field[i] == 0)) i++;
	for(; i < width && field[i]; i++) {
		char c = field[i];
		if(c == ' ' || c == 0) break;
		if(c < '0' || c > '7') break;
		v = (v << 3) + (unsigned long long)(c - '0');
	}
	return v;
}

static void append_data_padded(CtBuf* out, const unsigned char* data, size_t len) {
	if(len) ct_buf_addn(out, (const char*)data, len);
	size_t pad = (512 - (len % 512)) % 512;
	if(pad) {
		char z[512];
		memset(z, 0, sizeof(z));
		ct_buf_addn(out, z, pad);
	}
}

static void tar_write_raw_header(CtBuf* out, const char* name, char type,
		unsigned long long mode, unsigned long long size, unsigned long long mtime,
		const char* linkname, int write_long_name, int write_long_link) {
	TarHeader h;
	memset(&h, 0, sizeof(h));
	snprintf(h.name, sizeof(h.name), "%s", name ? name : "");
	put_octal(h.mode, sizeof(h.mode), mode & 07777);
	put_octal(h.uid, sizeof(h.uid), 0);
	put_octal(h.gid, sizeof(h.gid), 0);
	put_octal(h.size, sizeof(h.size), size);
	put_octal(h.mtime, sizeof(h.mtime), mtime);
	memset(h.chksum, ' ', sizeof(h.chksum));
	h.typeflag = type;
	snprintf(h.linkname, sizeof(h.linkname), "%s", linkname ? linkname : "");
	memcpy(h.magic, "ustar", 5);
	memcpy(h.version, "00", 2);
	snprintf(h.uname, sizeof(h.uname), "root");
	snprintf(h.gname, sizeof(h.gname), "root");
	unsigned int sum = 0;
	const unsigned char* p = (const unsigned char*)&h;
	size_t i;
	for(i = 0; i < sizeof(h); i++) sum += p[i];
	char csum[8];
	snprintf(csum, sizeof(csum), "%06o", sum);
	memcpy(h.chksum, csum, 6);
	h.chksum[6] = '\0';
	h.chksum[7] = ' ';
	(void)write_long_name;
	(void)write_long_link;
	ct_buf_addn(out, (const char*)&h, sizeof(h));
}

static void tar_write_header(CtBuf* out, const char* name, char type,
		unsigned long long mode, unsigned long long size, unsigned long long mtime,
		const char* linkname) {
	if(name && strlen(name) > 100) {
		/* GNU LongLink entry */
		size_t nlen = strlen(name) + 1;
		tar_write_raw_header(out, "././@LongLink", 'L', 0644, nlen, 0, NULL, 0, 0);
		append_data_padded(out, (const unsigned char*)name, nlen);
	}
	if(linkname && strlen(linkname) > 100) {
		size_t llen = strlen(linkname) + 1;
		tar_write_raw_header(out, "././@LongLink", 'K', 0644, llen, 0, NULL, 0, 0);
		append_data_padded(out, (const unsigned char*)linkname, llen);
	}
	char truncname[101];
	snprintf(truncname, sizeof(truncname), "%s", name ? name : "");
	char trunc_link[101];
	snprintf(trunc_link, sizeof(trunc_link), "%s", linkname ? linkname : "");
	tar_write_raw_header(out, truncname, type, mode, size, mtime, trunc_link, 0, 0);
}

static int name_cmp(const void* a, const void* b) {
	return strcmp(*(const char* const*)a, *(const char* const*)b);
}

static void verbose_print(const TarOpts* o, const char* msg) {
	FILE* fp = (o->create && (o->archive == NULL || strcmp(o->archive, "-") == 0)) ? stderr : stdout;
	fprintf(fp, "%s\n", msg);
}

static int add_path(CtBuf* out, const char* fs_path, const char* arc_raw, const TarOpts* o) {
	/* archive name without leading '/' */
	const char* arc = arc_raw;
	while(*arc == '/') arc++;
	if(*arc == 0) arc = ".";
	if(is_excluded(o, arc)) return 0;
	struct stat st;
	if(lstat(fs_path, &st) != 0) {
		fprintf(stderr, "%s: %s: %s\n", prog, fs_path, strerror(errno));
		return -1;
	}
	if(S_ISLNK(st.st_mode)) {
		char target[PATH_MAX + 1];
		ssize_t n = readlink(fs_path, target, PATH_MAX);
		if(n < 0) n = 0;
		target[n] = 0;
		tar_write_header(out, arc, '2', 0777, 0, (unsigned long long)st.st_mtime, target);
		if(o->verbose) verbose_print(o, arc);
		return 0;
	}
	if(S_ISDIR(st.st_mode)) {
		CtBuf an;
		ct_buf_init(&an);
		ct_buf_add(&an, arc);
		if(an.len == 0 || an.data[an.len - 1] != '/') ct_buf_addc(&an, '/');
		tar_write_header(out, an.data, '5', (st.st_mode & 0777) | 0700, 0,
			(unsigned long long)st.st_mtime, NULL);
		if(o->verbose) verbose_print(o, an.data);
		DIR* d = opendir(fs_path);
		if(d == NULL) {
			fprintf(stderr, "%s: %s: %s\n", prog, fs_path, strerror(errno));
			ct_buf_free(&an);
			return -1;
		}
		char** names = NULL;
		int nnames = 0;
		struct dirent* de;
		while((de = readdir(d)) != NULL) {
			if(strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
			names = (char**)ct_xrealloc(names, (size_t)(nnames + 1) * sizeof(char*));
			names[nnames++] = ct_xstrdup(de->d_name);
		}
		closedir(d);
		qsort(names, (size_t)nnames, sizeof(char*), name_cmp);
		int rc = 0;
		int i;
		for(i = 0; i < nnames; i++) {
			char* child_fs = join_path(fs_path, names[i]);
			char* child_arc = join_path(an.data, names[i]);
			if(add_path(out, child_fs, child_arc, o) != 0) rc = -1;
			free(child_fs);
			free(child_arc);
			free(names[i]);
		}
		free(names);
		ct_buf_free(&an);
		return rc;
	}
	if(S_ISREG(st.st_mode)) {
		FILE* fp = fopen(fs_path, "rb");
		if(fp == NULL) {
			fprintf(stderr, "%s: %s: %s\n", prog, fs_path, strerror(errno));
			return -1;
		}
		unsigned long long fsize = (unsigned long long)st.st_size;
		tar_write_header(out, arc, '0', st.st_mode & 0777, fsize,
			(unsigned long long)st.st_mtime, NULL);
		if(o->verbose) verbose_print(o, arc);
		unsigned char buf[65536];
		unsigned long long left = fsize;
		while(left > 0) {
			size_t want = left > sizeof(buf) ? sizeof(buf) : (size_t)left;
			size_t n = fread(buf, 1, want, fp);
			if(n == 0) break;
			ct_buf_addn(out, (const char*)buf, n);
			left -= n;
		}
		fclose(fp);
		/* pad to 512 bytes for declared size (fill missing bytes with zero) */
		size_t written = fsize - left;
		if(left > 0) {
			size_t z = (size_t)left;
			unsigned char zbuf[512];
			memset(zbuf, 0, sizeof(zbuf));
			while(z > 0) {
				size_t c = z > sizeof(zbuf) ? sizeof(zbuf) : z;
				ct_buf_addn(out, (const char*)zbuf, c);
				z -= c;
			}
		}
		(void)written;
		size_t pad = (512 - (fsize % 512)) % 512;
		if(pad) {
			unsigned char zbuf[512];
			memset(zbuf, 0, sizeof(zbuf));
			ct_buf_addn(out, (const char*)zbuf, pad);
		}
		return 0;
	}
	fprintf(stderr, "%s: %s: unsupported file type, skipped\n", prog, fs_path);
	return 0;
}

/* Strip leading '/' for archive storage without mutating. */
static char* strip_leading_slashes(const char* p) {
	while(*p == '/') p++;
	return ct_xstrdup(*p ? p : ".");
}

static int read_all(FILE* fp, CtBuf* out) {
	unsigned char buf[65536];
	for(;;) {
		size_t n = fread(buf, 1, sizeof(buf), fp);
		if(n > 0) ct_buf_addn(out, (const char*)buf, n);
		if(n < sizeof(buf)) {
			if(ferror(fp)) return -1;
			break;
		}
	}
	return 0;
}

static int mkdir_p(const char* path, int mode) {
	if(path == NULL || path[0] == 0) return 0;
	char* tmp = ct_xstrdup(path);
	size_t len = strlen(tmp);
	while(len > 1 && tmp[len - 1] == '/') tmp[--len] = 0;
	size_t i;
	for(i = 1; i <= len; i++) {
		if(tmp[i] == '/' || tmp[i] == 0) {
			char saved = tmp[i];
			tmp[i] = 0;
			if(tmp[0] != 0) {
				if(mkdir(tmp, (mode_t)mode) != 0 && errno != EEXIST) {
					/* try stat: maybe exists */
					struct stat st;
					if(stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) {
						fprintf(stderr, "%s: cannot mkdir '%s': %s\n", prog, tmp, strerror(errno));
						free(tmp);
						return -1;
					}
				}
			}
			tmp[i] = saved;
		}
	}
	free(tmp);
	return 0;
}

static int path_is_safe(const char* path) {
	if(path[0] == '/') return 0;
	const char* p = path;
	while(*p) {
		const char* s = p;
		while(*p && *p != '/') p++;
		size_t n = (size_t)(p - s);
		if(n == 2 && s[0] == '.' && s[1] == '.') return 0;
		if(*p == '/') p++;
	}
	return 1;
}

static char* strip_components(const char* path, int n) {
	if(n <= 0) return ct_xstrdup(path);
	const char* p = path;
	while(*p == '/') p++;
	int skipped = 0;
	while(skipped < n) {
		while(*p && *p != '/') p++;
		if(*p == '/') p++;
		else return ct_xstrdup("");
		skipped++;
	}
	return ct_xstrdup(p);
}

static int member_selected(const TarOpts* o, const char* name) {
	if(o->nmembers == 0) return 1;
	int i;
	char* ncopy = ct_xstrdup(name);
	size_t nl = strlen(ncopy);
	while(nl > 0 && ncopy[nl - 1] == '/') ncopy[--nl] = 0;
	for(i = 0; i < o->nmembers; i++) {
		char* m = ct_xstrdup(o->members[i]);
		size_t ml = strlen(m);
		while(ml > 0 && m[ml - 1] == '/') m[--ml] = 0;
		int match = 0;
		if(strcmp(ncopy, m) == 0) match = 1;
		else if(strncmp(ncopy, m, ml) == 0 && ncopy[ml] == '/') match = 1;
		free(m);
		if(match) { free(ncopy); return 1; }
	}
	free(ncopy);
	return 0;
}

static void mode_string(unsigned long long mode, char type, char* out) {
	char c = '-';
	if(type == '5' || type == 'D') c = 'd';
	else if(type == '2') c = 'l';
	out[0] = c;
	out[1] = (mode & 0400) ? 'r' : '-';
	out[2] = (mode & 0200) ? 'w' : '-';
	out[3] = (mode & 0100) ? 'x' : '-';
	out[4] = (mode & 0040) ? 'r' : '-';
	out[5] = (mode & 0020) ? 'w' : '-';
	out[6] = (mode & 0010) ? 'x' : '-';
	out[7] = (mode & 0004) ? 'r' : '-';
	out[8] = (mode & 0002) ? 'w' : '-';
	out[9] = (mode & 0001) ? 'x' : '-';
	out[10] = 0;
}

static void print_verbose_header(const TarHeader* h, unsigned long long size, const char* name) {
	char ms[11];
	mode_string(get_octal(h->mode, sizeof(h->mode)), h->typeflag, ms);
	struct tm tmv;
	time_t mt = (time_t)get_octal(h->mtime, sizeof(h->mtime));
	struct tm* tp = localtime(&mt);
	char datebuf[64];
	if(tp) {
		tmv = *tp;
		strftime(datebuf, sizeof(datebuf), "%Y-%m-%d %H:%M", &tmv);
	}
	else snprintf(datebuf, sizeof(datebuf), "%lld", (long long)mt);
	printf("%s %llu/%llu %10llu %s %s", ms,
		get_octal(h->uid, sizeof(h->uid)), get_octal(h->gid, sizeof(h->gid)),
		size, datebuf, name);
	if(h->typeflag == '2' && h->linkname[0]) {
		printf(" -> %.100s", h->linkname);
	}
	printf("\n");
}

static int extract_or_list(const unsigned char* data, size_t len, TarOpts* o) {
	size_t off = 0;
	char* longname = NULL;
	char* longlink = NULL;
	int status = 0;
	while(off + 512 <= len) {
		const TarHeader* h = (const TarHeader*)(data + off);
		int allzero = 1;
		size_t i;
		for(i = 0; i < 512; i++) {
			if(((const unsigned char*)h)[i] != 0) { allzero = 0; break; }
		}
		if(allzero) break;
		/* checksum verify */
		unsigned long long stored = get_octal(h->chksum, sizeof(h->chksum));
		unsigned int sum = 0;
		const unsigned char* hp = (const unsigned char*)h;
		for(i = 0; i < 512; i++) {
			if(i >= 148 && i < 156) sum += ' ';
			else sum += hp[i];
		}
		if(stored != sum) {
			fprintf(stderr, "%s: This does not look like a tar archive (bad checksum)\n", prog);
			free(longname); free(longlink);
			return -1;
		}
		unsigned long long size = get_octal(h->size, sizeof(h->size));
		size_t padded = (size_t)((size + 511) / 512 * 512);
		const unsigned char* payload = data + off + 512;
		if(off + 512 + padded > len) {
			fprintf(stderr, "%s: Unexpected EOF in archive\n", prog);
			status = 1;
			break;
		}
		if(h->typeflag == 'L') {
			free(longname);
			longname = ct_xstrndup((const char*)payload, (size_t)size);
			size_t ln = strlen(longname);
			while(ln > 0 && longname[ln - 1] == 0) longname[--ln] = 0;
			off += 512 + padded;
			continue;
		}
		if(h->typeflag == 'K') {
			free(longlink);
			longlink = ct_xstrndup((const char*)payload, (size_t)size);
			size_t ln = strlen(longlink);
			while(ln > 0 && longlink[ln - 1] == 0) longlink[--ln] = 0;
			off += 512 + padded;
			continue;
		}
		CtBuf namebuf;
		ct_buf_init(&namebuf);
		if(longname != NULL) {
			ct_buf_add(&namebuf, longname);
			free(longname); longname = NULL;
		}
		else {
			char prefix[156];
			memcpy(prefix, h->prefix, 155);
			prefix[155] = 0;
			if(prefix[0] && memcmp(h->magic, "ustar", 5) == 0)
				ct_buf_add(&namebuf, prefix), ct_buf_addc(&namebuf, '/');
			char nm[101];
			memcpy(nm, h->name, 100);
			nm[100] = 0;
			ct_buf_add(&namebuf, nm);
		}
		char linkname[101];
		if(longlink != NULL) {
			snprintf(linkname, sizeof(linkname), "%s", longlink);
			free(longlink); longlink = NULL;
		}
		else {
			memcpy(linkname, h->linkname, 100);
			linkname[100] = 0;
		}
		const char* name = namebuf.data;
		if(!member_selected(o, name)) {
			ct_buf_free(&namebuf);
			off += 512 + padded;
			continue;
		}
		if(o->list) {
			if(o->verbose) print_verbose_header(h, size, name);
			else printf("%s\n", name);
			ct_buf_free(&namebuf);
			off += 512 + padded;
			continue;
		}
		/* extract */
		char* rel = strip_components(name, o->strip_components);
		if(rel[0] == 0) { free(rel); ct_buf_free(&namebuf); off += 512 + padded; continue; }
		if(!path_is_safe(rel)) {
			fprintf(stderr, "%s: skipping unsafe path '%s'\n", prog, rel);
			status = 1;
			free(rel); ct_buf_free(&namebuf); off += 512 + padded; continue;
		}
		size_t rl = strlen(rel);
		while(rl > 1 && rel[rl - 1] == '/') rel[--rl] = 0;
		char type = h->typeflag ? h->typeflag : '0';
		if(type == '5') {
			if(mkdir_p(rel, (int)((get_octal(h->mode, sizeof(h->mode)) & 0777) | 0700)) != 0) status = 1;
			else if(o->verbose) printf("%s/\n", rel);
		}
		else if(type == '2') {
			char* dn = dir_name_copy(rel);
			mkdir_p(dn, 0755);
			free(dn);
			if(symlink(linkname, rel) != 0) {
				if(errno == ENOSYS || errno == EOPNOTSUPP) {
					/* no symlinks on EwokOS: copy target if it exists */
					struct stat tst;
					if(stat(linkname, &tst) == 0 && S_ISREG(tst.st_mode)) {
						FILE* in = fopen(linkname, "rb");
						FILE* out = fopen(rel, "wb");
						if(in && out) {
							char b[8192]; size_t n;
							while((n = fread(b, 1, sizeof(b), in)) > 0) fwrite(b, 1, n, out);
						}
						if(in) fclose(in);
						if(out) fclose(out);
					}
					else fprintf(stderr, "%s: symlinks not supported, skipped '%s'\n", prog, rel);
				}
				else {
					fprintf(stderr, "%s: cannot create symlink '%s': %s\n", prog, rel, strerror(errno));
					status = 1;
				}
			}
			else if(o->verbose) printf("%s -> %s\n", rel, linkname);
		}
		else if(type == '1') {
			char* dn = dir_name_copy(rel);
			mkdir_p(dn, 0755);
			free(dn);
			if(link(linkname, rel) != 0) {
				if(errno == ENOSYS || errno == EOPNOTSUPP) {
					FILE* in = fopen(linkname, "rb");
					if(in != NULL) {
						FILE* out = fopen(rel, "wb");
						if(out) {
							char b[8192]; size_t n;
							while((n = fread(b, 1, sizeof(b), in)) > 0) fwrite(b, 1, n, out);
							fclose(out);
						}
						fclose(in);
					}
					else fprintf(stderr, "%s: hard links not supported, skipped '%s'\n", prog, rel);
				}
				else {
					fprintf(stderr, "%s: cannot create hard link '%s': %s\n", prog, rel, strerror(errno));
					status = 1;
				}
			}
			else if(o->verbose) printf("%s link to %s\n", rel, linkname);
		}
		else if(type == '0' || type == '\0' || type == '7') {
			char* dn = dir_name_copy(rel);
			if(mkdir_p(dn, 0755) != 0) status = 1;
			free(dn);
			FILE* fp = fopen(rel, "wb");
			if(fp == NULL) {
				fprintf(stderr, "%s: cannot create '%s': %s\n", prog, rel, strerror(errno));
				status = 1;
			}
			else {
				if(size > 0) fwrite(payload, 1, (size_t)size, fp);
				fclose(fp);
				int mode = (int)(get_octal(h->mode, sizeof(h->mode)) & 0777);
				if(mode) chmod(rel, mode);
				if(o->verbose) printf("%s\n", rel);
			}
		}
		else {
			if(o->verbose) fprintf(stderr, "%s: skipping unsupported archive entry type '%c' for '%s'\n", prog, type, rel);
		}
		free(rel);
		ct_buf_free(&namebuf);
		off += 512 + padded;
	}
	free(longname);
	free(longlink);
	return status ? -1 : 0;
}

static int parse_cluster(const char* p, int* ip, int argc, char** argv, TarOpts* o) {
	for(; *p; p++) {
		char c = *p;
		if(c == 'c') o->create = 1;
		else if(c == 'x') o->extract = 1;
		else if(c == 't') o->list = 1;
		else if(c == 'z') o->gzip = 1;
		else if(c == 'v') o->verbose = 1;
		else if(c == 'p') { /* preserve permissions: default */ }
		else if(c == 'j') { fprintf(stderr, "%s: bzip2 compression not supported\n", prog); return -1; }
		else if(c == 'f' || c == 'C') {
			const char* val;
			if(p[1]) { val = p + 1; p += strlen(p) - 1; }
			else {
				if(*ip + 1 >= argc) { fprintf(stderr, "%s: option requires an argument -- '%c'\n", prog, c); return -1; }
				val = argv[++(*ip)];
			}
			if(c == 'f') o->archive = val;
			else o->chdir_dir = val;
		}
		else {
			fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c);
			return -1;
		}
	}
	return 0;
}

int main(int argc, char** argv) {
	TarOpts o;
	memset(&o, 0, sizeof(o));
	char** operands = (char**)ct_xcalloc((size_t)argc + 2, sizeof(char*));
	int noperands = 0;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) operands[noperands++] = argv[i];
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("tar (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--create") == 0) { o.create = 1; continue; }
		if(strcmp(a, "--extract") == 0 || strcmp(a, "--get") == 0) { o.extract = 1; continue; }
		if(strcmp(a, "--list") == 0) { o.list = 1; continue; }
		if(strcmp(a, "--gzip") == 0) { o.gzip = 1; continue; }
		if(strcmp(a, "--verbose") == 0) { o.verbose = 1; continue; }
		if(strncmp(a, "--file=", 7) == 0) { o.archive = a + 7; continue; }
		if(strcmp(a, "--file") == 0) { if(++i >= argc) { usage(stderr); return 2; } o.archive = argv[i]; continue; }
		if(strncmp(a, "--directory=", 12) == 0) { o.chdir_dir = a + 12; continue; }
		if(strcmp(a, "--directory") == 0) { if(++i >= argc) { usage(stderr); return 2; } o.chdir_dir = argv[i]; continue; }
		if(strncmp(a, "--strip-components=", 19) == 0) { o.strip_components = atoi(a + 19); continue; }
		if(strcmp(a, "--strip-components") == 0) { if(++i >= argc) { usage(stderr); return 2; } o.strip_components = atoi(argv[i]); continue; }
		if(strncmp(a, "--exclude=", 10) == 0) {
			o.excludes = (char**)ct_xrealloc(o.excludes, (size_t)(o.nexcludes + 1) * sizeof(char*));
			o.excludes[o.nexcludes++] = ct_xstrdup(a + 10);
			continue;
		}
		if(strcmp(a, "--no-same-owner") == 0 || strcmp(a, "--no-same-permissions") == 0) continue;
		if(a[0] == '-' && a[1] != 0) {
			if(parse_cluster(a + 1, &i, argc, argv, &o) != 0) return 2;
			continue;
		}
		if(i == 1 && a[0] != 0 && strspn(a, "cxtzvjfC") == strlen(a)) {
			if(parse_cluster(a, &i, argc, argv, &o) != 0) return 2;
			continue;
		}
		operands[noperands++] = argv[i];
	}
	int modes = o.create + o.extract + o.list;
	if(modes != 1) {
		fprintf(stderr, "%s: You must specify exactly one of -c, -x, -t\n", prog);
		usage(stderr);
		return 2;
	}
	if(o.archive == NULL) {
		fprintf(stderr, "%s: archive file (-f) is required\n", prog);
		return 2;
	}
	if(o.chdir_dir != NULL && !o.create && !o.list) {
		/* chdir for extraction happens after the archive is opened below */
	}
	if(o.create) {
		if(noperands == 0) {
			fprintf(stderr, "%s: Cowardly refusing to create an empty archive\n", prog);
			return 2;
		}
		CtBuf arch;
		ct_buf_init(&arch);
		int rc = 0;
		for(i = 0; i < noperands; i++) {
			char* arc = strip_leading_slashes(operands[i]);
			/* remove trailing slash except root */
			size_t l = strlen(arc);
			while(l > 1 && arc[l - 1] == '/') arc[--l] = 0;
			char* fs_path = o.chdir_dir ? join_path(o.chdir_dir, operands[i]) : ct_xstrdup(operands[i]);
			if(add_path(&arch, fs_path, arc, &o) != 0) rc = 1;
			free(fs_path);
			free(arc);
		}
		unsigned char zz[1024];
		memset(zz, 0, sizeof(zz));
		ct_buf_addn(&arch, (const char*)zz, sizeof(zz));
		if(rc != 0) {
			ct_buf_free(&arch);
			free(operands);
			return 1;
		}
		unsigned char* outbuf = NULL;
		size_t outlen = 0;
		if(o.gzip) {
			if(ct_z_deflate_buf((const unsigned char*)arch.data, arch.len, &outbuf, &outlen, 31, 6) != 0) {
				fprintf(stderr, "%s: gzip compression failed\n", prog);
				ct_buf_free(&arch);
				return 1;
			}
		}
		FILE* fp = (strcmp(o.archive, "-") == 0) ? stdout : fopen(o.archive, "wb");
		if(fp == NULL) {
			fprintf(stderr, "%s: cannot open '%s': %s\n", prog, o.archive, strerror(errno));
			free(outbuf); ct_buf_free(&arch); free(operands);
			return 1;
		}
		int werr = 0;
		if(o.gzip) {
			if(outlen > 0 && fwrite(outbuf, 1, outlen, fp) != outlen) werr = 1;
			free(outbuf);
		}
		else {
			if(arch.len > 0 && fwrite(arch.data, 1, arch.len, fp) != arch.len) werr = 1;
		}
		if(fp != stdout) fclose(fp);
		else fflush(stdout);
		ct_buf_free(&arch);
		free(operands);
		if(werr) { fprintf(stderr, "%s: write error\n", prog); return 1; }
		return 0;
	}
	/* list or extract */
	FILE* fp = (strcmp(o.archive, "-") == 0) ? stdin : fopen(o.archive, "rb");
	if(fp == NULL) {
		fprintf(stderr, "%s: %s: %s\n", prog, o.archive, strerror(errno));
		free(operands);
		return 1;
	}
	CtBuf raw;
	ct_buf_init(&raw);
	if(read_all(fp, &raw) != 0) {
		fprintf(stderr, "%s: read error on '%s'\n", prog, o.archive);
		if(fp != stdin) fclose(fp);
		ct_buf_free(&raw);
		return 1;
	}
	if(fp != stdin) fclose(fp);
	unsigned char* data = (unsigned char*)raw.data;
	size_t dlen = raw.len;
	unsigned char* inflated = NULL;
	int is_gz = (dlen >= 2 && data[0] == 0x1f && data[1] == 0x8b);
	if(o.gzip || is_gz) {
		if(ct_z_inflate_buf(data, dlen, &inflated, &dlen, 47) != 0) {
			fprintf(stderr, "%s: gzip decompression failed\n", prog);
			ct_buf_free(&raw);
			return 1;
		}
		data = inflated;
	}
	if(o.chdir_dir != NULL && !o.list) {
		if(chdir(o.chdir_dir) != 0) {
			fprintf(stderr, "%s: cannot change directory to '%s': %s\n", prog, o.chdir_dir, strerror(errno));
			free(inflated);
			ct_buf_free(&raw);
			free(operands);
			return 2;
		}
	}
	if(o.nmembers == 0) {
		o.members = operands;
		o.nmembers = noperands;
	}
	int rc = extract_or_list(data, dlen, &o);
	free(inflated);
	ct_buf_free(&raw);
	free(operands);
	return rc == 0 ? 0 : 1;
}
