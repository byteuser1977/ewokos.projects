/* Shared gzip/gunzip implementation; included by gzip.c and gunzip.c. */
#include <clitools.h>
#include <ct_zlib.h>
#include <unistd.h>
#include <sys/stat.h>
#include <dirent.h>
#include <time.h>
#include <ctype.h>
#if !defined(__ewokos__)
#include <utime.h>
#endif

struct GzipOpts {
	int decompress, to_stdout, force, keep, verbose, quiet, test_only, list_mode;
	int recursive, no_name, level;
	const char* suffix;
};

static const char* gzip_prog_name = "gzip";

static void gz_usage(FILE* out) {
	fprintf(out, "Usage: %s [OPTION]... [FILE]...\n", gzip_prog_name);
	fprintf(out, "Compress or uncompress FILEs (by default, compress FILEs in-place).\n");
	fprintf(out, "  -c, --stdout      write on standard output, keep original files unchanged\n");
	fprintf(out, "  -d, --decompress  decompress\n");
	fprintf(out, "  -f, --force       force overwrite of output file\n");
	fprintf(out, "  -k, --keep        keep (don't delete) input files\n");
	fprintf(out, "  -l, --list        list compressed file contents\n");
	fprintf(out, "  -n, --no-name     do not save or restore the original name and timestamp\n");
	fprintf(out, "  -N, --name        save or restore the original name and timestamp\n");
	fprintf(out, "  -q, --quiet       suppress all warnings\n");
	fprintf(out, "  -r, --recursive   operate recursively on directories\n");
	fprintf(out, "  -S, --suffix=SUF  use suffix SUF on compressed files\n");
	fprintf(out, "  -t, --test        test compressed file integrity\n");
	fprintf(out, "  -v, --verbose     verbose mode\n");
	fprintf(out, "  -1 .. -9, --fast, --best  compression level\n");
	fprintf(out, "      --help / --version\n");
}

static int gz_ends_with(const char* s, const char* suffix) {
	size_t sl = strlen(s), xl = strlen(suffix);
	return sl >= xl && strcmp(s + sl - xl, suffix) == 0;
}

static char* gz_make_out_name(const char* in, const struct GzipOpts* o, int compressing) {
	const char* suf = o->suffix ? o->suffix : ".gz";
	if(compressing) {
		CtBuf b;
		ct_buf_init(&b);
		ct_buf_add(&b, in);
		ct_buf_add(&b, suf);
		return b.data;
	}
	if(gz_ends_with(in, suf)) {
		size_t n = strlen(in) - strlen(suf);
		return ct_xstrndup(in, n);
	}
	if(o->suffix == NULL) {
		if(gz_ends_with(in, ".tgz") || gz_ends_with(in, ".taz")) {
			size_t n = strlen(in) - 4;
			CtBuf b;
			ct_buf_init(&b);
			ct_buf_addn(&b, in, n);
			ct_buf_add(&b, ".tar");
			return b.data;
		}
	}
	return NULL;
}

static int gz_copy_metadata(const char* in, const char* out, const struct stat* st) {
	(void)in;
	if(st != NULL) {
		chmod(out, st->st_mode & 0777);
#ifdef __ewokos__
		/* utime is declared in sys/time.h */
#else
		struct utimbuf tb;
		tb.actime = st->st_atime;
		tb.modtime = st->st_mtime;
		utime(out, &tb);
#endif
	}
	return 0;
}

static int gz_compress_file(const char* inpath, const struct GzipOpts* o) {
	FILE* in = NULL;
	int is_stdin = (inpath == NULL || strcmp(inpath, "-") == 0);
	if(is_stdin) in = stdin;
	else {
		in = fopen(inpath, "rb");
		if(in == NULL) {
			fprintf(stderr, "%s: %s: %s\n", gzip_prog_name, inpath, strerror(errno));
			return -1;
		}
	}
	struct stat st;
	int have_st = (!is_stdin && fstat(fileno(in), &st) == 0);
	const char* outpath = NULL;
	char* outname = NULL;
	FILE* out = NULL;
	if(o->to_stdout || is_stdin) out = stdout;
	else {
		outname = gz_make_out_name(inpath, o, 1);
		outpath = outname;
		/* refuse double compression unless -f? GNU: already has suffix warning */
		struct stat exist;
		if(stat(outpath, &exist) == 0 && !o->force) {
			fprintf(stderr, "%s: %s already exists; use -f to force overwrite\n", gzip_prog_name, outpath);
			free(outname);
			if(in != stdin) fclose(in);
			return -1;
		}
		out = fopen(outpath, "wb");
		if(out == NULL) {
			fprintf(stderr, "%s: %s: %s\n", gzip_prog_name, outpath, strerror(errno));
			free(outname);
			if(in != stdin) fclose(in);
			return -1;
		}
	}
	unsigned long mtime = (unsigned long)(time(NULL));
	if(have_st) mtime = (unsigned long)st.st_mtime;
	const char* hdr_name = NULL;
	if(!o->no_name && !is_stdin) hdr_name = inpath;
	int rc = ct_z_deflate_stream(in, out, 31, o->level, hdr_name, is_stdin && o->no_name ? 0 : mtime);
	if(in != stdin) fclose(in);
	if(out != stdout) {
		if(fclose(out) != 0) rc = -1;
	}
	else fflush(stdout);
	if(rc != 0) {
		fprintf(stderr, "%s: compression failed\n", gzip_prog_name);
		if(outpath) unlink(outpath);
		free(outname);
		return -1;
	}
	if(outpath != NULL) {
		if(have_st) gz_copy_metadata(inpath, outpath, &st);
		if(!o->keep) unlink(inpath);
		if(o->verbose && !o->quiet) fprintf(stderr, "%s:\t compressed to %s\n", inpath, outpath);
	}
	free(outname);
	return 0;
}

static int gz_decompress_file(const char* inpath, const struct GzipOpts* o) {
	FILE* in = NULL;
	int is_stdin = (inpath == NULL || strcmp(inpath, "-") == 0);
	if(is_stdin) in = stdin;
	else {
		in = fopen(inpath, "rb");
		if(in == NULL) {
			fprintf(stderr, "%s: %s: %s\n", gzip_prog_name, inpath, strerror(errno));
			return -1;
		}
	}
	struct stat st;
	int have_st = (!is_stdin && fstat(fileno(in), &st) == 0);
	if(o->list_mode) {
		if(is_stdin) {
			fprintf(stderr, "%s: -l not supported for stdin\n", gzip_prog_name);
			if(in != stdin) fclose(in);
			return -1;
		}
		/* seek to end to read ISIZE trailer */
		if(fseek(in, 0, SEEK_END) != 0) { fclose(in); return -1; }
		long fsz = ftell(in);
		unsigned char tr[4] = {0,0,0,0};
		if(fsz >= 4 && fseek(in, -4, SEEK_END) == 0) {
			if(fread(tr, 1, 4, in) != 4) {}
		}
		unsigned long long usize = (unsigned long long)tr[0] | ((unsigned long long)tr[1] << 8)
			| ((unsigned long long)tr[2] << 16) | ((unsigned long long)tr[3] << 24);
		unsigned long long csize = fsz > 0 ? (unsigned long long)fsz : 0;
		char* outn = gz_make_out_name(inpath, o, 0);
		double ratio = usize > 0 ? 100.0 * (1.0 - (double)csize / (double)usize) : 0.0;
		printf("%10llu %10llu %6.1f%%  %s\n", csize, usize, ratio, outn ? outn : inpath);
		free(outn);
		fclose(in);
		return 0;
	}
	const char* outpath = NULL;
	char* outname = NULL;
	FILE* out = NULL;
	if(o->to_stdout || is_stdin) out = stdout;
	else if(o->test_only) {
		out = fopen("/dev/null", "wb");
		if(out == NULL) {
			fprintf(stderr, "%s: cannot open /dev/null: %s\n", gzip_prog_name, strerror(errno));
			if(in != stdin) fclose(in);
			return -1;
		}
	}
	else {
		outname = gz_make_out_name(inpath, o, 0);
		if(outname == NULL) {
			fprintf(stderr, "%s: %s: unknown suffix -- ignored\n", gzip_prog_name, inpath);
			if(in != stdin) fclose(in);
			return -1;
		}
		outpath = outname;
		struct stat exist;
		if(stat(outpath, &exist) == 0 && !o->force) {
			fprintf(stderr, "%s: %s already exists; use -f to force overwrite\n", gzip_prog_name, outpath);
			free(outname);
			if(in != stdin) fclose(in);
			return -1;
		}
		out = fopen(outpath, "wb");
		if(out == NULL) {
			fprintf(stderr, "%s: %s: %s\n", gzip_prog_name, outpath, strerror(errno));
			free(outname);
			if(in != stdin) fclose(in);
			return -1;
		}
	}
	int rc = ct_z_inflate_stream(in, out, 31, 1);
	if(in != stdin) fclose(in);
	if(out != stdout) {
		if(fclose(out) != 0) rc = -1;
	}
	else fflush(stdout);
	if(rc != 0) {
		fprintf(stderr, "%s: %s: not in gzip format or corrupt compressed data\n",
			gzip_prog_name, is_stdin ? "(stdin)" : inpath);
		if(outpath) unlink(outpath);
		free(outname);
		return -1;
	}
	if(o->test_only) {
		if(o->verbose && !o->quiet) fprintf(stderr, "%s:\t OK\n", is_stdin ? "(stdin)" : inpath);
		free(outname);
		return 0;
	}
	if(outpath != NULL) {
		if(have_st) gz_copy_metadata(inpath, outpath, &st);
		if(!o->keep) unlink(inpath);
		if(o->verbose && !o->quiet) fprintf(stderr, "%s:\t decompressed to %s\n", inpath, outpath);
	}
	free(outname);
	return 0;
}

static int gz_process_dir(const char* dir, const struct GzipOpts* o);

static int gz_process_one(const char* path, const struct GzipOpts* o, int from_recursion) {
	struct stat st;
	if(stat(path, &st) != 0) {
		fprintf(stderr, "%s: %s: %s\n", gzip_prog_name, path, strerror(errno));
		return -1;
	}
	if(S_ISDIR(st.st_mode)) {
		if(!o->recursive) {
			fprintf(stderr, "%s: %s is a directory -- ignored\n", gzip_prog_name, path);
			return -1;
		}
		return gz_process_dir(path, o);
	}
	if(!S_ISREG(st.st_mode)) {
		fprintf(stderr, "%s: %s is not a regular file -- ignored\n", gzip_prog_name, path);
		return -1;
	}
	(void)from_recursion;
	if(o->decompress) {
		if(o->to_stdout || o->test_only || o->list_mode) return gz_decompress_file(path, o);
		char* outn = gz_make_out_name(path, o, 0);
		int have_suffix = (outn != NULL);
		free(outn);
		if(!have_suffix) {
			if(o->force && gz_ends_with(path, ".gz")) return gz_decompress_file(path, o);
			fprintf(stderr, "%s: %s: unknown suffix -- ignored\n", gzip_prog_name, path);
			return -1;
		}
		return gz_decompress_file(path, o);
	}
	else {
		if(gz_ends_with(path, o->suffix ? o->suffix : ".gz") && !o->force) {
			fprintf(stderr, "%s: %s already has .gz suffix -- unchanged\n", gzip_prog_name, path);
			return -1;
		}
		return gz_compress_file(path, o);
	}
}

static int gz_name_cmp(const void* a, const void* b) {
	return strcmp(*(const char* const*)a, *(const char* const*)b);
}

static int gz_process_dir(const char* dir, const struct GzipOpts* o) {
	DIR* d = opendir(dir);
	if(d == NULL) {
		fprintf(stderr, "%s: %s: %s\n", gzip_prog_name, dir, strerror(errno));
		return -1;
	}
	char** names = NULL;
	int n = 0;
	struct dirent* de;
	while((de = readdir(d)) != NULL) {
		if(strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
		names = (char**)ct_xrealloc(names, (size_t)(n + 1) * sizeof(char*));
		names[n++] = ct_xstrdup(de->d_name);
	}
	closedir(d);
	qsort(names, (size_t)n, sizeof(char*), gz_name_cmp);
	int status = 0;
	int i;
	for(i = 0; i < n; i++) {
		CtBuf p;
		ct_buf_init(&p);
		ct_buf_add(&p, dir);
		if(p.len == 0 || p.data[p.len - 1] != '/') ct_buf_addc(&p, '/');
		ct_buf_add(&p, names[i]);
		struct stat st;
		if(stat(p.data, &st) == 0) {
			if(S_ISDIR(st.st_mode)) {
				if(gz_process_dir(p.data, o) != 0) status = 1;
			}
			else {
				const char* suf = o->suffix ? o->suffix : ".gz";
				int matches = gz_ends_with(p.data, suf) ||
					(o->suffix == NULL && (gz_ends_with(p.data, ".tgz") || gz_ends_with(p.data, ".taz")));
				if(o->decompress) {
					if(matches) { if(gz_process_one(p.data, o, 1) != 0) status = 1; }
				}
				else {
					if(!matches) { if(gz_process_one(p.data, o, 1) != 0) status = 1; }
				}
			}
		}
		ct_buf_free(&p);
		free(names[i]);
	}
	free(names);
	return status ? -1 : 0;
}

static int ct_gzip_main(int argc, char** argv, int default_decompress) {
	struct GzipOpts o;
	memset(&o, 0, sizeof(o));
	o.decompress = default_decompress;
	o.level = 6;
	if(getenv("GZIP")) { /* ignore GZIP env for safety/consistency */ }
	const char** files = (const char**)ct_xcalloc((size_t)argc + 2, sizeof(char*));
	int nfiles = 0;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) files[nfiles++] = argv[i];
			break;
		}
		if(strcmp(a, "--help") == 0) { gz_usage(stdout); free(files); return 0; }
		if(strcmp(a, "--version") == 0) { printf("%s (EwokOS clitools) 1.0\n", gzip_prog_name); free(files); return 0; }
		if(strcmp(a, "--stdout") == 0 || strcmp(a, "--to-stdout") == 0) { o.to_stdout = 1; continue; }
		if(strcmp(a, "--decompress") == 0 || strcmp(a, "--uncompress") == 0) { o.decompress = 1; continue; }
		if(strcmp(a, "--force") == 0) { o.force = 1; continue; }
		if(strcmp(a, "--keep") == 0) { o.keep = 1; continue; }
		if(strcmp(a, "--verbose") == 0) { o.verbose = 1; continue; }
		if(strcmp(a, "--quiet") == 0 || strcmp(a, "--silent") == 0) { o.quiet = 1; continue; }
		if(strcmp(a, "--test") == 0) { o.test_only = 1; continue; }
		if(strcmp(a, "--list") == 0) { o.list_mode = 1; continue; }
		if(strcmp(a, "--recursive") == 0) { o.recursive = 1; continue; }
		if(strcmp(a, "--no-name") == 0) { o.no_name = 1; continue; }
		if(strcmp(a, "--name") == 0) { o.no_name = 0; continue; }
		if(strcmp(a, "--fast") == 0) { o.level = 1; continue; }
		if(strcmp(a, "--best") == 0) { o.level = 9; continue; }
		if(strncmp(a, "--suffix=", 9) == 0) { o.suffix = a + 9; continue; }
		if(strcmp(a, "--suffix") == 0) { if(++i >= argc) { gz_usage(stderr); free(files); return 2; } o.suffix = argv[i]; continue; }
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c >= '1' && c <= '9') o.level = c - '0';
				else if(c == 'c') o.to_stdout = 1;
				else if(c == 'd') o.decompress = 1;
				else if(c == 'f') o.force = 1;
				else if(c == 'k') o.keep = 1;
				else if(c == 'v') o.verbose = 1;
				else if(c == 'q') o.quiet = 1;
				else if(c == 't') o.test_only = 1;
				else if(c == 'l') o.list_mode = 1;
				else if(c == 'r') o.recursive = 1;
				else if(c == 'n') o.no_name = 1;
				else if(c == 'N') o.no_name = 0;
				else if(c == 'S') {
					if(*p) { o.suffix = p; p += strlen(p); }
					else { if(++i >= argc) { gz_usage(stderr); free(files); return 2; } o.suffix = argv[i]; }
					break;
				}
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", gzip_prog_name, c); gz_usage(stderr); free(files); return 2; }
			}
			continue;
		}
		files[nfiles++] = a;
	}
	if(o.test_only || o.list_mode) o.decompress = 1;
	int status = 0;
	if(nfiles == 0) {
		if(o.decompress) {
			if(gz_decompress_file(NULL, &o) != 0) status = 1;
		}
		else {
			if(gz_compress_file(NULL, &o) != 0) status = 1;
		}
	}
	else {
		for(i = 0; i < nfiles; i++) {
			if(gz_process_one(files[i], &o, 0) != 0) status = 1;
		}
	}
	free(files);
	return status ? 1 : 0;
}
