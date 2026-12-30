/* cut - remove sections from each line of files.
   Supports -b, -c, -f, -d, -s, --complement, --output-delimiter. */
#include <clitools.h>
#include <limits.h>

static const char* prog = "cut";

static void usage(FILE* out) {
	fprintf(out, "Usage: cut OPTION... [FILE]...\n");
	fprintf(out, "Print selected parts of lines from each FILE to standard output.\n");
	fprintf(out, "  -b, --bytes=LIST        select only these bytes\n");
	fprintf(out, "  -c, --characters=LIST   select only these characters\n");
	fprintf(out, "  -d, --delimiter=DELIM   use DELIM instead of TAB for field delimiter\n");
	fprintf(out, "  -f, --fields=LIST       select only these fields\n");
	fprintf(out, "  -s, --only-delimited    do not print lines not containing delimiters\n");
	fprintf(out, "      --complement        complement the set of selected bytes/chars/fields\n");
	fprintf(out, "      --output-delimiter=STRING  use STRING as the output delimiter\n");
}

typedef struct {
	long start; /* 1-based; 1 if omitted */
	long end;   /* LONG_MAX if open-ended */
} Range;

typedef struct {
	Range* v;
	int n;
	int cap;
} Ranges;

static void ranges_add(Ranges* r, long s, long e) {
	if(r->n == r->cap) {
		r->cap = r->cap == 0 ? 8 : r->cap * 2;
		r->v = (Range*)ct_xrealloc(r->v, (size_t)r->cap * sizeof(Range));
	}
	r->v[r->n].start = s;
	r->v[r->n].end = e;
	r->n++;
}

static int cmp_range(const void* a, const void* b) {
	const Range* x = (const Range*)a;
	const Range* y = (const Range*)b;
	if(x->start < y->start) return -1;
	if(x->start > y->start) return 1;
	if(x->end < y->end) return -1;
	if(x->end > y->end) return 1;
	return 0;
}

static int parse_ranges(const char* spec, Ranges* out) {
	const char* p = spec;
	while(*p) {
		long s = 1, e = -1;
		int has_s = 0, has_e = 0;
		if(*p >= '0' && *p <= '9') {
			char* endp;
			s = strtol(p, &endp, 10);
			p = endp;
			has_s = 1;
		}
		if(*p == '-') {
			p++;
			if(*p >= '0' && *p <= '9') {
				char* endp;
				e = strtol(p, &endp, 10);
				p = endp;
				has_e = 1;
			}
		}
		else {
			if(!has_s)
				return -1;
			e = s;
			has_e = 1;
		}
		if(!has_s && !has_e)
			return -1;
		if(!has_s) s = 1;
		if(!has_e || (has_e && e < 0)) e = LONG_MAX;
		if(s < 1 || e < s)
			return -1;
		ranges_add(out, s, e);
		if(*p == ',') { p++; if(!*p) return -1; continue; }
		if(!*p) break;
		return -1;
	}
	return out->n > 0 ? 0 : -1;
}

static void ranges_normalize(Ranges* r) {
	if(r->n <= 1) return;
	qsort(r->v, (size_t)r->n, sizeof(Range), cmp_range);
	int w = 1;
	int i;
	for(i = 1; i < r->n; i++) {
		if(r->v[i].start <= r->v[w - 1].end || (r->v[w - 1].end == LONG_MAX)) {
			if(r->v[i].end > r->v[w - 1].end)
				r->v[w - 1].end = r->v[i].end;
		}
		else {
			r->v[w++] = r->v[i];
		}
	}
	r->n = w;
}

static int in_ranges(const Ranges* r, long pos, int complement) {
	int i;
	int found = 0;
	for(i = 0; i < r->n; i++) {
		if(pos >= r->v[i].start && pos <= r->v[i].end) { found = 1; break; }
		if(r->v[i].start > pos) break;
	}
	return complement ? !found : found;
}

static void process_chars(const char* line, size_t len, const Ranges* r, int complement, int delim) {
	size_t i;
	for(i = 0; i < len; i++) {
		if(in_ranges(r, (long)i + 1, complement))
			fputc((unsigned char)line[i], stdout);
	}
	if(delim) fputc('\n', stdout);
}

static void process_fields(const char* line, size_t len, const Ranges* r, int complement,
		char delim, const char* out_delim, int suppress) {
	/* split into fields */
	int nfields = 1;
	size_t i;
	int has_delim = 0;
	for(i = 0; i < len; i++) {
		if(line[i] == delim) { has_delim = 1; nfields++; }
	}
	if(!has_delim) {
		if(!suppress) {
			fwrite(line, 1, len, stdout);
			fputc('\n', stdout);
		}
		return;
	}
	size_t* starts = (size_t*)ct_xmalloc((size_t)nfields * sizeof(size_t));
	size_t* ends = (size_t*)ct_xmalloc((size_t)nfields * sizeof(size_t));
	int f = 0;
	size_t s = 0;
	for(i = 0; i <= len; i++) {
		if(i == len || line[i] == delim) {
			starts[f] = s;
			ends[f] = i;
			f++;
			s = i + 1;
		}
	}
	int first = 1;
	for(f = 0; f < nfields; f++) {
		if(!in_ranges(r, (long)f + 1, complement))
			continue;
		if(!first) fputs(out_delim, stdout);
		fwrite(line + starts[f], 1, ends[f] - starts[f], stdout);
		first = 0;
	}
	fputc('\n', stdout);
	free(starts);
	free(ends);
}

int main(int argc, char** argv) {
	int mode = 0; /* 'b', 'c', 'f' */
	const char* list = NULL;
	char delim = '\t';
	const char* out_delim = NULL;
	int suppress = 0;
	int complement = 0;
	const char** files = (const char**)ct_xcalloc((size_t)argc + 1, sizeof(char*));
	int nfiles = 0;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) files[nfiles++] = argv[i];
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("cut (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--complement") == 0) { complement = 1; continue; }
		if(strcmp(a, "--only-delimited") == 0) { suppress = 1; continue; }
		if(strncmp(a, "--bytes=", 8) == 0) { mode = 'b'; list = a + 8; continue; }
		if(strncmp(a, "--characters=", 13) == 0) { mode = 'c'; list = a + 13; continue; }
		if(strncmp(a, "--fields=", 9) == 0) { mode = 'f'; list = a + 9; continue; }
		if(strcmp(a, "--bytes") == 0 || strcmp(a, "--characters") == 0 || strcmp(a, "--fields") == 0) {
			if(++i >= argc) { fprintf(stderr, "%s: option requires an argument\n", prog); return 1; }
			mode = a[2] == 'b' ? 'b' : (a[2] == 'c' ? 'c' : 'f');
			list = argv[i];
			continue;
		}
		if(strncmp(a, "--delimiter=", 12) == 0) { if(a[12]) delim = a[12]; continue; }
		if(strcmp(a, "--delimiter") == 0) {
			if(++i >= argc) { fprintf(stderr, "%s: option requires an argument\n", prog); return 1; }
			if(argv[i][0]) delim = argv[i][0];
			continue;
		}
		if(strncmp(a, "--output-delimiter=", 19) == 0) { out_delim = a + 19; continue; }
		if(strcmp(a, "--output-delimiter") == 0) {
			if(++i >= argc) { fprintf(stderr, "%s: option requires an argument\n", prog); return 1; }
			out_delim = argv[i];
			continue;
		}
		if(a[0] == '-' && a[1] != 0) {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == 'b' || c == 'c' || c == 'f') {
					mode = c;
					if(*p) { list = p; p += strlen(p); }
					else {
						if(++i >= argc) { fprintf(stderr, "%s: option requires an argument -- '%c'\n", prog, c); return 1; }
						list = argv[i];
					}
				}
				else if(c == 'd') {
					const char* val;
					if(*p) { val = p; p += strlen(p); }
					else {
						if(++i >= argc) { fprintf(stderr, "%s: option requires an argument -- 'd'\n", prog); return 1; }
						val = argv[i];
					}
					if(val[0] == '\\' && val[1] == 't' && val[2] == 0) delim = '\t';
					else if(val[0]) delim = val[0];
				}
				else if(c == 's') suppress = 1;
				else {
					fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c);
					usage(stderr);
					return 1;
				}
			}
			continue;
		}
		files[nfiles++] = a;
	}
	if(mode == 0 || list == NULL) {
		fprintf(stderr, "%s: you must specify a list of bytes, characters, or fields\n", prog);
		usage(stderr);
		return 1;
	}
	Ranges r;
	r.v = NULL; r.n = r.cap = 0;
	if(parse_ranges(list, &r) != 0) {
		fprintf(stderr, "%s: invalid byte, character or field list\n", prog);
		return 1;
	}
	ranges_normalize(&r);
	if(out_delim == NULL) {
		static char dbuf[2];
		dbuf[0] = delim; dbuf[1] = 0;
		out_delim = dbuf;
	}
	if(nfiles == 0) files[nfiles++] = "-";
	int failed = 0;
	for(i = 0; i < nfiles; i++) {
		FILE* fp = stdin;
		if(strcmp(files[i], "-") != 0) {
			fp = fopen(files[i], "r");
			if(fp == NULL) {
				fprintf(stderr, "%s: %s: %s\n", prog, files[i], strerror(errno));
				failed = 1;
				continue;
			}
		}
		char* line;
		size_t len;
		while((line = ct_readline(fp, &len)) != NULL) {
			int had_nl = len > 0 && line[len - 1] == '\n';
			ct_chomp(line, &len);
			if(mode == 'f')
				process_fields(line, len, &r, complement, delim, out_delim, suppress);
			else
				process_chars(line, len, &r, complement, had_nl ? 1 : 0);
			free(line);
		}
		if(fp != stdin) fclose(fp);
	}
	free(r.v);
	free(files);
	return failed ? 1 : 0;
}
