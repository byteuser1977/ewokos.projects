/* zip - package and compress files into a .zip archive.
   Stores files using deflate (-lz) or stored method; supports -r -q -v -0..-9 -j -x. */
#include <clitools.h>
#include <ct_zlib.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <dirent.h>
#include <time.h>

static const char* prog = "zip";

static void usage(FILE* out) {
	fprintf(out, "Usage: zip [-r] [-q] [-v] [-0|-1..-9] [-j] [-x PATTERN] archive.zip file...\n");
	fprintf(out, "  -r            recurse into directories\n");
	fprintf(out, "  -q            quiet operation\n");
	fprintf(out, "  -v            verbose\n");
	fprintf(out, "  -0            store files without compression\n");
	fprintf(out, "  -1..-9        compression level\n");
	fprintf(out, "  -j            junk (don't record) directory names\n");
	fprintf(out, "  -x PATTERN    exclude files matching PATTERN\n");
	fprintf(out, "      --help / --version\n");
}

static void put16(unsigned char* p, unsigned int v) {
	p[0] = (unsigned char)(v & 0xff);
	p[1] = (unsigned char)((v >> 8) & 0xff);
}
static void put32(unsigned char* p, unsigned long v) {
	p[0] = (unsigned char)(v & 0xff);
	p[1] = (unsigned char)((v >> 8) & 0xff);
	p[2] = (unsigned char)((v >> 16) & 0xff);
	p[3] = (unsigned char)((v >> 24) & 0xff);
}

static void dos_datetime(time_t t, unsigned int* dostime, unsigned int* dosdate) {
	struct tm* tm = localtime(&t);
	if(tm == NULL) {
		*dostime = 0; *dosdate = (1 << 5) | 1;
		return;
	}
	int year = tm->tm_year + 1900;
	if(year < 1980) year = 1980;
	if(year > 2107) year = 2107;
	*dosdate = (unsigned int)(((year - 1980) << 9) | ((tm->tm_mon + 1) << 5) | tm->tm_mday);
	*dostime = (unsigned int)(((tm->tm_hour) << 11) | (tm->tm_min << 5) | (tm->tm_sec / 2));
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

static char* base_name_dup(const char* p) {
	size_t n = strlen(p);
	while(n > 1 && p[n - 1] == '/') n--;
	size_t i = n;
	while(i > 0 && p[i - 1] != '/') i--;
	return ct_xstrndup(p + i, n - i);
}

static char* join_path(const char* a, const char* b) {
	CtBuf r;
	ct_buf_init(&r);
	ct_buf_add(&r, a);
	if(r.len == 0 || r.data[r.len - 1] != '/') ct_buf_addc(&r, '/');
	ct_buf_add(&r, b);
	return r.data;
}

static int name_cmp(const void* a, const void* b) {
	return strcmp(*(const char* const*)a, *(const char* const*)b);
}

typedef struct {
	char* arcname;
	unsigned int method;
	unsigned int dostime, dosdate;
	unsigned long crc;
	unsigned long csize, usize;
	unsigned long offset;
	unsigned int ext_attr;
} ZipEntry;

typedef struct {
	CtBuf data;
	ZipEntry* entries;
	int nents;
	int capents;
	char* archive_path;
	int recursive, quiet, verbose, junk, store;
	int level;
	char** excludes;
	int nexcludes;
	int status;
} ZipCtx;

static char* normalize_arc(const char* in, int junk) {
	if(junk) return base_name_dup(in);
	const char* p = in;
	while(*p == '/') p++;
	while(p[0] == '.' && p[1] == '/') p += 2;
	if(*p == 0) p = ".";
	return ct_xstrdup(p);
}

static int is_excluded(ZipCtx* c, const char* arc) {
	int i;
	char* base = base_name_dup(arc);
	for(i = 0; i < c->nexcludes; i++) {
		if(wildmatch(c->excludes[i], arc) || wildmatch(c->excludes[i], base)) {
			free(base);
			return 1;
		}
	}
	free(base);
	return 0;
}

static int add_entry_meta(ZipCtx* c, const char* arc, unsigned int method,
		unsigned int dostime, unsigned int dosdate, unsigned long crc,
		unsigned long csize, unsigned long usize, unsigned long offset, unsigned int ext_attr) {
	if(c->nents == c->capents) {
		c->capents = c->capents == 0 ? 16 : c->capents * 2;
		c->entries = (ZipEntry*)ct_xrealloc(c->entries, (size_t)c->capents * sizeof(ZipEntry));
	}
	ZipEntry* e = &c->entries[c->nents++];
	memset(e, 0, sizeof(*e));
	e->arcname = ct_xstrdup(arc);
	e->method = method;
	e->dostime = dostime;
	e->dosdate = dosdate;
	e->crc = crc;
	e->csize = csize;
	e->usize = usize;
	e->offset = offset;
	e->ext_attr = ext_attr;
	return 0;
}

static void write_local(ZipCtx* c, const char* arc, unsigned int method,
		unsigned int dostime, unsigned int dosdate, unsigned long crc,
		const unsigned char* comp, unsigned long csize, unsigned long usize,
		unsigned int ext_attr) {
	unsigned long offset = (unsigned long)c->data.len;
	unsigned char h[30];
	memset(h, 0, sizeof(h));
	put32(h + 0, 0x04034b50UL);
	put16(h + 4, 20);
	put16(h + 6, 0);
	put16(h + 8, method);
	put16(h + 10, dostime);
	put16(h + 12, dosdate);
	put32(h + 14, crc);
	put32(h + 18, csize);
	put32(h + 22, usize);
	put16(h + 26, (unsigned int)strlen(arc));
	put16(h + 28, 0);
	ct_buf_addn(&c->data, (const char*)h, sizeof(h));
	ct_buf_addn(&c->data, arc, strlen(arc));
	if(csize > 0) ct_buf_addn(&c->data, (const char*)comp, csize);
	add_entry_meta(c, arc, method, dostime, dosdate, crc, csize, usize, offset, ext_attr);
}

static int add_file(ZipCtx* c, const char* fs_path, const char* arc) {
	struct stat st;
	if(lstat(fs_path, &st) != 0) {
		fprintf(stderr, "%s: %s: %s\n", prog, fs_path, strerror(errno));
		c->status = 1;
		return -1;
	}
	if(S_ISDIR(st.st_mode)) {
		CtBuf d;
		ct_buf_init(&d);
		ct_buf_add(&d, arc);
		if(d.len == 0 || d.data[d.len - 1] != '/') ct_buf_addc(&d, '/');
		if(is_excluded(c, d.data)) { ct_buf_free(&d); return 0; }
		if(!c->recursive) {
			fprintf(stderr, "%s: %s is a directory (use -r)\n", prog, fs_path);
			ct_buf_free(&d);
			return -1;
		}
		unsigned int dt, dd;
		dos_datetime(st.st_mtime, &dt, &dd);
		unsigned int attr = (unsigned int)((040755UL << 16) | 0x10);
		write_local(c, d.data, 0, dt, dd, 0, NULL, 0, 0, attr);
		if(!c->quiet) printf("  adding: %s%s\n", d.data, "");
		DIR* dir = opendir(fs_path);
		if(dir == NULL) {
			fprintf(stderr, "%s: %s: %s\n", prog, fs_path, strerror(errno));
			ct_buf_free(&d);
			c->status = 1;
			return -1;
		}
		char** names = NULL;
		int nnames = 0;
		struct dirent* de;
		while((de = readdir(dir)) != NULL) {
			if(strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
			names = (char**)ct_xrealloc(names, (size_t)(nnames + 1) * sizeof(char*));
			names[nnames++] = ct_xstrdup(de->d_name);
		}
		closedir(dir);
		qsort(names, (size_t)nnames, sizeof(char*), name_cmp);
		int i;
		for(i = 0; i < nnames; i++) {
			char* cfs = join_path(fs_path, names[i]);
			char* carc;
			if(c->junk) carc = ct_xstrdup(names[i]);
			else {
				CtBuf ab;
				ct_buf_init(&ab);
				ct_buf_add(&ab, d.data);
				ct_buf_add(&ab, names[i]);
				carc = ab.data;
			}
			if(strcmp(cfs, c->archive_path) != 0)
				add_file(c, cfs, carc);
			free(cfs);
			free(carc);
			free(names[i]);
		}
		free(names);
		ct_buf_free(&d);
		return 0;
	}
	if(!S_ISREG(st.st_mode)) {
		fprintf(stderr, "%s: %s: unsupported file type, skipped\n", prog, fs_path);
		return 0;
	}
	if(is_excluded(c, arc)) return 0;
	FILE* fp = fopen(fs_path, "rb");
	if(fp == NULL) {
		fprintf(stderr, "%s: %s: %s\n", prog, fs_path, strerror(errno));
		c->status = 1;
		return -1;
	}
	CtBuf raw;
	ct_buf_init(&raw);
	unsigned char buf[65536];
	size_t n;
	while((n = fread(buf, 1, sizeof(buf), fp)) > 0) ct_buf_addn(&raw, (const char*)buf, n);
	int rerr = ferror(fp);
	fclose(fp);
	if(rerr) {
		fprintf(stderr, "%s: error reading '%s'\n", prog, fs_path);
		ct_buf_free(&raw);
		c->status = 1;
		return -1;
	}
	unsigned long crc = crc32(0L, Z_NULL, 0);
	if(raw.len > 0) crc = crc32(crc, (const Bytef*)raw.data, (uInt)raw.len);
	unsigned int method = 0;
	unsigned char* comp = NULL;
	size_t comp_len = 0;
	if(!c->store && raw.len > 0) {
		if(ct_z_deflate_buf((const unsigned char*)raw.data, raw.len, &comp, &comp_len, -15, c->level) == 0) {
			if(comp_len < raw.len) method = 8;
			else { free(comp); comp = NULL; comp_len = 0; }
		}
	}
	if(method == 0) {
		comp = (unsigned char*)raw.data;
		comp_len = raw.len;
	}
	unsigned int dt, dd;
	dos_datetime(st.st_mtime, &dt, &dd);
	unsigned int mode = (unsigned int)(st.st_mode & 0777);
	if(mode == 0) mode = 0644;
	unsigned int ext_attr = ((0100000UL | mode) << 16);
	write_local(c, arc, method, dt, dd, crc, comp, (unsigned long)comp_len,
		(unsigned long)raw.len, ext_attr);
	if(!c->quiet) {
		if(c->verbose) {
			printf("  adding: %s (method=%s, %lu -> %lu bytes)\n", arc,
				method == 8 ? "deflate" : "stored", (unsigned long)raw.len, (unsigned long)comp_len);
		}
		else printf("  adding: %s\n", arc);
	}
	if(method == 8) free(comp);
	ct_buf_free(&raw);
	return 0;
}

static void write_central(ZipCtx* c) {
	unsigned long cd_offset = (unsigned long)c->data.len;
	int i;
	for(i = 0; i < c->nents; i++) {
		ZipEntry* e = &c->entries[i];
		unsigned char h[46];
		memset(h, 0, sizeof(h));
		put32(h + 0, 0x02014b50UL);
		put16(h + 4, 0x031e); /* version made by: Unix, 3.0 */
		put16(h + 6, 20);
		put16(h + 8, 0);
		put16(h + 10, e->method);
		put16(h + 12, e->dostime);
		put16(h + 14, e->dosdate);
		put32(h + 16, e->crc);
		put32(h + 20, e->csize);
		put32(h + 24, e->usize);
		put16(h + 28, (unsigned int)strlen(e->arcname));
		put16(h + 30, 0);
		put16(h + 32, 0);
		put16(h + 34, 0);
		put16(h + 36, 0);
		put32(h + 38, e->ext_attr);
		put32(h + 42, e->offset);
		ct_buf_addn(&c->data, (const char*)h, sizeof(h));
		ct_buf_addn(&c->data, e->arcname, strlen(e->arcname));
	}
	unsigned long cd_size = (unsigned long)c->data.len - cd_offset;
	unsigned char eocd[22];
	memset(eocd, 0, sizeof(eocd));
	put32(eocd + 0, 0x06054b50UL);
	put16(eocd + 4, 0);
	put16(eocd + 6, 0);
	put16(eocd + 8, (unsigned int)c->nents);
	put16(eocd + 10, (unsigned int)c->nents);
	put32(eocd + 12, cd_size);
	put32(eocd + 16, cd_offset);
	put16(eocd + 20, 0);
	ct_buf_addn(&c->data, (const char*)eocd, sizeof(eocd));
}

int main(int argc, char** argv) {
	ZipCtx c;
	memset(&c, 0, sizeof(c));
	ct_buf_init(&c.data);
	c.level = 6;
	const char** files = (const char**)ct_xcalloc((size_t)argc + 2, sizeof(char*));
	int nfiles = 0;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) files[nfiles++] = argv[i];
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("zip (EwokOS clitools) 1.0\n"); return 0; }
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				char ch = *p++;
				if(ch == 'r') c.recursive = 1;
				else if(ch == 'q') c.quiet = 1;
				else if(ch == 'v') c.verbose = 1;
				else if(ch == 'j') c.junk = 1;
				else if(ch == '0') c.store = 1;
				else if(ch >= '1' && ch <= '9') c.level = ch - '0';
				else if(ch == 'x') {
					const char* pat;
					if(*p) { pat = p; p += strlen(p); }
					else { if(++i >= argc) { usage(stderr); return 2; } pat = argv[i]; }
					c.excludes = (char**)ct_xrealloc(c.excludes, (size_t)(c.nexcludes + 1) * sizeof(char*));
					c.excludes[c.nexcludes++] = ct_xstrdup(pat);
					break;
				}
				else if(ch == 'f' || ch == 'u') { /* accepted, overwrite behavior */ }
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, ch); usage(stderr); return 2; }
			}
			continue;
		}
		files[nfiles++] = a;
	}
	if(nfiles < 2) { usage(stderr); free(files); return 2; }
	c.archive_path = ct_xstrdup(files[0]);
	int status = 0;
	for(i = 1; i < nfiles; i++) {
		char* arc = normalize_arc(files[i], c.junk);
		if(add_file(&c, files[i], arc) != 0) status = 1;
		free(arc);
	}
	write_central(&c);
	FILE* fp = (strcmp(c.archive_path, "-") == 0) ? stdout : fopen(c.archive_path, "wb");
	if(fp == NULL) {
		fprintf(stderr, "%s: cannot create '%s': %s\n", prog, c.archive_path, strerror(errno));
		free(files);
		return 1;
	}
	int werr = 0;
	if(c.data.len > 0 && fwrite(c.data.data, 1, c.data.len, fp) != c.data.len) werr = 1;
	if(fp != stdout) fclose(fp); else fflush(stdout);
	if(werr) { fprintf(stderr, "%s: write error\n", prog); status = 1; }
	for(i = 0; i < c.nents; i++) free(c.entries[i].arcname);
	free(c.entries);
	ct_buf_free(&c.data);
	for(i = 0; i < c.nexcludes; i++) free(c.excludes[i]);
	free(c.excludes);
	free(c.archive_path);
	free(files);
	return status ? 1 : 0;
}
