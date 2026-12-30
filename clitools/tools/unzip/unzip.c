/* unzip - list, test and extract files from a .zip archive.
   Supports stored (0) and deflate (8) entries. */
#include <clitools.h>
#include <ct_zlib.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>

static const char* prog = "unzip";

static void usage(FILE* out) {
	fprintf(out, "Usage: unzip [OPTION]... ARCHIVE.zip [FILE]...\n");
	fprintf(out, "  -l            list archive contents (short format)\n");
	fprintf(out, "  -t            test archive integrity\n");
	fprintf(out, "  -v            verbose listing\n");
	fprintf(out, "  -p            extract files to stdout\n");
	fprintf(out, "  -d DIR        extract files into DIR\n");
	fprintf(out, "  -j            junk paths (extract basenames only)\n");
	fprintf(out, "  -o            overwrite existing files without prompting\n");
	fprintf(out, "  -n            never overwrite existing files\n");
	fprintf(out, "  -q            quiet\n");
	fprintf(out, "  -x PATTERN    exclude files matching PATTERN\n");
	fprintf(out, "      --help / --version\n");
}

static unsigned int rd16(const unsigned char* p) {
	return (unsigned int)p[0] | ((unsigned int)p[1] << 8);
}
static unsigned long rd32(const unsigned char* p) {
	return (unsigned long)p[0] | ((unsigned long)p[1] << 8)
		| ((unsigned long)p[2] << 16) | ((unsigned long)p[3] << 24);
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
	if(r.len > 0 && r.data[r.len - 1] != '/') ct_buf_addc(&r, '/');
	ct_buf_add(&r, b);
	return r.data;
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

static char* dir_name_copy(const char* p) {
	const char* b = p + strlen(p);
	while(b > p && b[-1] != '/') b--;
	if(b == p) return ct_xstrdup(".");
	if(b - p == 1) return ct_xstrdup("/");
	return ct_xstrndup(p, (size_t)(b - p - 1));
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

typedef struct {
	int list_mode, verbose, test_mode, to_stdout, quiet, junk, overwrite, never;
	int status;
	const char* dest_dir;
	char** excludes;
	int nexcludes;
	char** members;
	int nmembers;
} UnzipOpts;

static int excluded(const UnzipOpts* o, const char* name) {
	int i;
	char* base = base_name_dup(name);
	for(i = 0; i < o->nexcludes; i++) {
		if(wildmatch(o->excludes[i], name) || wildmatch(o->excludes[i], base)) {
			free(base);
			return 1;
		}
	}
	free(base);
	return 0;
}

static int selected(const UnzipOpts* o, const char* name) {
	if(o->nexcludes > 0 && excluded(o, name)) return 0;
	if(o->nmembers == 0) return 1;
	int i;
	char* ncopy = ct_xstrdup(name);
	size_t nl = strlen(ncopy);
	while(nl > 0 && ncopy[nl - 1] == '/') ncopy[--nl] = 0;
	for(i = 0; i < o->nmembers; i++) {
		const char* pat = o->members[i];
		if(wildmatch(pat, ncopy) || strstr(pat, "*") || strstr(pat, "?")) {
			if(wildmatch(pat, ncopy)) { free(ncopy); return 1; }
		}
		size_t pl = strlen(pat);
		if(pl > 0 && pat[pl - 1] == '/') pl--;
		if((nl == pl && strncmp(ncopy, pat, pl) == 0) ||
			(nl > pl && strncmp(ncopy, pat, pl) == 0 && ncopy[pl] == '/')) {
			free(ncopy);
			return 1;
		}
	}
	free(ncopy);
	return 0;
}

static void format_dos(unsigned int dostime, unsigned int dosdate, char* out, size_t n) {
	int year = 1980 + (int)((dosdate >> 9) & 0x7f);
	int mon = (int)((dosdate >> 5) & 0x0f);
	int day = (int)(dosdate & 0x1f);
	int hour = (int)((dostime >> 11) & 0x1f);
	int min = (int)((dostime >> 5) & 0x3f);
	snprintf(out, n, "%02d-%02d-%04d %02d:%02d", mon, day, year, hour, min);
}

int main(int argc, char** argv) {
	UnzipOpts o;
	memset(&o, 0, sizeof(o));
	const char** args = (const char**)ct_xcalloc((size_t)argc + 2, sizeof(char*));
	int nargs = 0;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) args[nargs++] = argv[i];
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); free(args); return 0; }
		if(strcmp(a, "--version") == 0) { printf("unzip (EwokOS clitools) 1.0\n"); free(args); return 0; }
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == 'l') o.list_mode = 1;
				else if(c == 't') o.test_mode = 1;
				else if(c == 'v') { o.verbose = 1; o.list_mode = 1; }
				else if(c == 'p') o.to_stdout = 1;
				else if(c == 'q') o.quiet = 1;
				else if(c == 'j') o.junk = 1;
				else if(c == 'o') o.overwrite = 1;
				else if(c == 'n') o.never = 1;
				else if(c == 'f' || c == 'u') { /* accepted */ }
				else if(c == 'd') {
					const char* v;
					if(*p) { v = p; p += strlen(p); }
					else { if(++i >= argc) { usage(stderr); free(args); return 2; } v = argv[i]; }
					o.dest_dir = v;
					break;
				}
				else if(c == 'x') {
					const char* v;
					if(*p) { v = p; p += strlen(p); }
					else { if(++i >= argc) { usage(stderr); free(args); return 2; } v = argv[i]; }
					o.excludes = (char**)ct_xrealloc(o.excludes, (size_t)(o.nexcludes + 1) * sizeof(char*));
					o.excludes[o.nexcludes++] = ct_xstrdup(v);
					break;
				}
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c); usage(stderr); free(args); return 2; }
			}
			continue;
		}
		args[nargs++] = a;
	}
	if(o.overwrite) o.never = 0;
	if(nargs == 0) { usage(stderr); free(args); return 2; }
	const char* archive = args[0];
	o.members = (char**)&args[1];
	o.nmembers = nargs - 1;
	FILE* fp = (strcmp(archive, "-") == 0) ? stdin : fopen(archive, "rb");
	if(fp == NULL) {
		fprintf(stderr, "%s: cannot open '%s': %s\n", prog, archive, strerror(errno));
		free(args);
		return 1;
	}
	CtBuf raw;
	ct_buf_init(&raw);
	if(read_all(fp, &raw) != 0) {
		fprintf(stderr, "%s: read error on '%s'\n", prog, archive);
		if(fp != stdin) fclose(fp);
		ct_buf_free(&raw);
		free(args);
		return 1;
	}
	if(fp != stdin) fclose(fp);
	const unsigned char* data = (const unsigned char*)raw.data;
	size_t len = raw.len;
	if(len < 22) {
		fprintf(stderr, "%s: cannot find zipfile directory in archive\n", prog);
		ct_buf_free(&raw); free(args);
		return 1;
	}
	/* locate EOCD */
	size_t eocd = (size_t)-1;
	size_t minpos = len > 65557 ? len - 65557 : 0;
	for(size_t pos = len - 22; ; pos--) {
		if(rd32(data + pos) == 0x06054b50UL) { eocd = pos; break; }
		if(pos == minpos) break;
	}
	if(eocd == (size_t)-1) {
		fprintf(stderr, "%s: cannot find zipfile directory in archive\n", prog);
		ct_buf_free(&raw); free(args);
		return 1;
	}
	unsigned int total_entries = rd16(data + eocd + 10);
	unsigned long cd_size = rd32(data + eocd + 12);
	unsigned long cd_offset = rd32(data + eocd + 16);
	if((size_t)cd_offset + cd_size > len) {
		fprintf(stderr, "%s: invalid zip archive (central directory out of range)\n", prog);
		ct_buf_free(&raw); free(args);
		return 1;
	}
	unsigned long long total_usize = 0;
	int listed = 0;
	if(o.list_mode && !o.quiet) {
		printf("Archive:  %s\n", archive);
		printf("  Length      Date    Time    Name\n");
		printf("---------  ---------- -----   ----\n");
	}
	size_t cpos = (size_t)cd_offset;
	unsigned int idx;
	for(idx = 0; idx < total_entries; idx++) {
		if(cpos + 46 > (size_t)cd_offset + cd_size || rd32(data + cpos) != 0x02014b50UL) {
			fprintf(stderr, "%s: bad central directory entry\n", prog);
			o.status = 1;
			break;
		}
		unsigned int flags = rd16(data + cpos + 8);
		unsigned int method = rd16(data + cpos + 10);
		unsigned int dostime = rd16(data + cpos + 12);
		unsigned int dosdate = rd16(data + cpos + 14);
		unsigned long crc = rd32(data + cpos + 16);
		unsigned long csize = rd32(data + cpos + 20);
		unsigned long usize = rd32(data + cpos + 24);
		unsigned int namelen = rd16(data + cpos + 28);
		unsigned int extralen = rd16(data + cpos + 30);
		unsigned int commentlen = rd16(data + cpos + 32);
		unsigned long ext_attr = rd32(data + cpos + 38);
		unsigned long lho = rd32(data + cpos + 42);
		if(cpos + 46 + namelen > len) { o.status = 1; break; }
		char* name = ct_xstrndup((const char*)data + cpos + 46, namelen);
		cpos += 46 + namelen + extralen + commentlen;
		int is_dir = (namelen > 0 && name[namelen - 1] == '/') ||
			(((ext_attr >> 16) & 0xf000) == 0x4000);
		if(!selected(&o, name)) { free(name); continue; }
		if(o.list_mode) {
			char datebuf[32];
			format_dos(dostime, dosdate, datebuf, sizeof(datebuf));
			if(o.verbose) {
				printf("%9lu  %s  method=%u  csize=%lu  crc=%08lx  %s\n", usize, datebuf,
					method, csize, crc, name);
			}
			else printf("%9lu  %s   %s\n", usize, datebuf, name);
			total_usize += usize;
			listed++;
			free(name);
			continue;
		}
		if(flags & 0x0001) {
			fprintf(stderr, "%s: encrypted entries are not supported: %s\n", prog, name);
			o.status = 1;
			free(name);
			continue;
		}
		/* validate local header */
		if((size_t)lho + 30 > len || rd32(data + lho) != 0x04034b50UL) {
			fprintf(stderr, "%s: bad local header for '%s'\n", prog, name);
			o.status = 1;
			free(name);
			continue;
		}
		unsigned int lnlen = rd16(data + lho + 26);
		unsigned int lextra = rd16(data + lho + 28);
		size_t dataoff = (size_t)lho + 30 + lnlen + lextra;
		if(dataoff + csize > len) {
			fprintf(stderr, "%s: truncated data for '%s'\n", prog, name);
			o.status = 1;
			free(name);
			continue;
		}
		if(is_dir) {
			/* directories have no data */
			if(!o.test_mode && !o.to_stdout && !o.junk) {
				if(!path_is_safe(name)) {
					fprintf(stderr, "%s: skipping unsafe path '%s'\n", prog, name);
					o.status = 1;
					free(name);
					continue;
				}
				char* rel = ct_xstrdup(name);
				if(o.dest_dir) { char* j = join_path(o.dest_dir, rel); free(rel); rel = j; }
				size_t rl = strlen(rel);
				while(rl > 1 && rel[rl - 1] == '/') rel[--rl] = 0;
				if(mkdir_p(rel, 0755) != 0) o.status = 1;
				free(rel);
			}
			free(name);
			continue;
		}
		unsigned char* out = NULL;
		size_t outlen = 0;
		const unsigned char* payload = data + dataoff;
		int ok = 1;
		if(method == 0) {
			if(csize < usize) ok = 0;
			else {
				out = (unsigned char*)ct_xmalloc(usize ? usize : 1);
				memcpy(out, payload, usize);
				outlen = usize;
			}
		}
		else if(method == 8) {
			if(ct_z_inflate_buf(payload, (size_t)csize, &out, &outlen, -15) != 0) ok = 0;
		}
		else {
			fprintf(stderr, "%s: unsupported compression method %u for '%s'\n", prog, method, name);
			ok = 0;
		}
		if(ok && outlen != usize) ok = 0;
		if(ok) {
			unsigned long crc2 = crc32(0L, Z_NULL, 0);
			if(outlen > 0) crc2 = crc32(crc2, out, (uInt)outlen);
			if(crc2 != crc) {
				fprintf(stderr, "%s: CRC mismatch for '%s'\n", prog, name);
				ok = 0;
			}
		}
		else if(method == 0 || method == 8) {
			fprintf(stderr, "%s: corrupt compressed data for '%s'\n", prog, name);
		}
		if(!ok) {
			o.status = 1;
			free(out);
			free(name);
			continue;
		}
		if(o.test_mode) {
			if(!o.quiet) printf("    testing: %s   OK\n", name);
			free(out);
			free(name);
			continue;
		}
		if(o.to_stdout) {
			if(outlen > 0) fwrite(out, 1, outlen, stdout);
			free(out);
			free(name);
			continue;
		}
		char* rel;
		if(o.junk) rel = base_name_dup(name);
		else rel = ct_xstrdup(name);
		if(!path_is_safe(rel) || rel[0] == 0) {
			fprintf(stderr, "%s: skipping unsafe path '%s'\n", prog, name);
			o.status = 1;
			free(rel); free(out); free(name);
			continue;
		}
		char* outpath = o.dest_dir ? join_path(o.dest_dir, rel) : ct_xstrdup(rel);
		struct stat exist;
		int exists = (stat(outpath, &exist) == 0);
		if(exists && o.never) {
			if(!o.quiet) printf("  skipping: %s (exists)\n", name);
			free(outpath); free(rel); free(out); free(name);
			continue;
		}
		char* dn = dir_name_copy(outpath);
		if(mkdir_p(dn, 0755) != 0) o.status = 1;
		free(dn);
		FILE* ofp = fopen(outpath, "wb");
		if(ofp == NULL) {
			fprintf(stderr, "%s: cannot create '%s': %s\n", prog, outpath, strerror(errno));
			o.status = 1;
			free(outpath); free(rel); free(out); free(name);
			continue;
		}
		if(outlen > 0) fwrite(out, 1, outlen, ofp);
		fclose(ofp);
		unsigned int mode = (unsigned int)((ext_attr >> 16) & 0777);
		if(mode) chmod(outpath, (mode_t)mode);
		if(!o.quiet) {
			printf("  %s: %s\n", method == 8 ? " inflating" : " extracting", name);
		}
		free(outpath);
		free(rel);
		free(out);
		free(name);
	}
	if(o.list_mode && !o.quiet) {
		printf("---------                     -------\n");
		printf("%9llu                     %d files\n", total_usize, listed);
	}
	if(o.test_mode && !o.quiet) {
		if(o.status == 0) printf("No errors detected in compressed data of %s.\n", archive);
		else printf("At least one error was detected in %s.\n", archive);
	}
	fflush(stdout);
	ct_buf_free(&raw);
	for(i = 0; i < o.nexcludes; i++) free(o.excludes[i]);
	free(o.excludes);
	free(args);
	return o.status ? 1 : 0;
}
