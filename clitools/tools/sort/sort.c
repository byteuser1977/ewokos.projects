/* sort - sort lines of text files.
   Supports -n -r -u -f -b -i -d -s -c -C -o FILE -t SEP -k KEYDEF -m -z. */
#include <clitools.h>
#include <ctype.h>

static const char* prog = "sort";

static void usage(FILE* out) {
	fprintf(out, "Usage: sort [OPTION]... [FILE]...\n");
	fprintf(out, "Write sorted concatenation of all FILE(s) to standard output.\n");
	fprintf(out, "  -b, --ignore-leading-blanks  ignore leading blanks\n");
	fprintf(out, "  -d, --dictionary-order      consider only blanks and alphanumeric characters\n");
	fprintf(out, "  -f, --ignore-case          fold lower case to upper case characters\n");
	fprintf(out, "  -i, --ignore-nonprinting   consider only printable characters\n");
	fprintf(out, "  -k, --key=KEYDEF           sort via a key\n");
	fprintf(out, "  -m, --merge                merge already sorted files\n");
	fprintf(out, "  -n, --numeric-sort         compare according to string numerical value\n");
	fprintf(out, "  -o, --output=FILE          write result to FILE instead of standard output\n");
	fprintf(out, "  -r, --reverse              reverse the result of comparisons\n");
	fprintf(out, "  -s, --stable               stabilize sort by disabling last-resort comparison\n");
	fprintf(out, "  -t, --field-separator=SEP  use SEP instead of non-blank to blank transition\n");
	fprintf(out, "  -u, --unique               output only the first of an equal run\n");
	fprintf(out, "  -c, --check                check for sorted input; do not sort\n");
	fprintf(out, "  -C, --check=quiet          like -c, but do not report first bad line\n");
	fprintf(out, "  -z, --zero-terminated      line delimiter is NUL, not newline\n");
}

typedef struct {
	int start_field; /* 1-based */
	int start_char;  /* 1-based, 0 = start of field */
	int end_field;   /* 0 = end of line */
	int end_char;    /* 0 = end of field */
	int has_end;
	int opt_n, opt_r, opt_f, opt_b, opt_i, opt_d;
} Key;

static int g_n = 0, g_r = 0, g_f = 0, g_b = 0, g_i = 0, g_d = 0;
static int g_stable = 0;
static int g_have_delim = 0;
static char g_delim = 0;
static int g_unique = 0;
static Key* g_keys = NULL;
static int g_nkeys = 0;

static void add_key(Key k) {
	g_keys = (Key*)ct_xrealloc(g_keys, (size_t)(g_nkeys + 1) * sizeof(Key));
	g_keys[g_nkeys++] = k;
}

static int parse_keydef(const char* def) {
	Key k;
	memset(&k, 0, sizeof(k));
	k.start_field = 1;
	int i = 0;
	char* endp = NULL;
	long v = strtol(def, &endp, 10);
	if(endp == def || v < 1) return -1;
	k.start_field = (int)v;
	i = (int)(endp - def);
	if(def[i] == '.') {
		i++;
		long c = strtol(def + i, &endp, 10);
		if(endp == def + i || c < 1) return -1;
		k.start_char = (int)c;
		i = (int)(endp - def);
	}
	if(def[i] == ',') {
		i++;
		const char* p = def + i;
		long e = strtol(p, &endp, 10);
		if(endp != p && e >= 1) {
			k.end_field = (int)e;
			k.has_end = 1;
			i = (int)(endp - def);
			if(def[i] == '.') {
				i++;
				long ec = strtol(def + i, &endp, 10);
				if(endp == def + i || ec < 1) return -1;
				k.end_char = (int)ec;
				i = (int)(endp - def);
			}
		}
		else {
			/* ",opts" with empty end is invalid; treat as no end */
			k.end_field = 0;
			k.has_end = 0;
		}
	}
	while(def[i]) {
		char c = def[i++];
		if(c == 'n') k.opt_n = 1;
		else if(c == 'r') k.opt_r = 1;
		else if(c == 'f') k.opt_f = 1;
		else if(c == 'b') k.opt_b = 1;
		else if(c == 'i') k.opt_i = 1;
		else if(c == 'd') k.opt_d = 1;
		else return -1;
	}
	add_key(k);
	return 0;
}

static void split_field(const char* line, int field, int* out_start, int* out_end) {
	int f = 0;
	size_t len = strlen(line);
	size_t i = 0;
	if(!g_have_delim) {
		/* default: whitespace-separated; skip leading blanks */
		while(i < len && (line[i] == ' ' || line[i] == '\t')) i++;
		f = 1;
		while(i < len) {
			size_t s = i;
			while(i < len && line[i] != ' ' && line[i] != '\t') i++;
			if(f == field) { *out_start = (int)s; *out_end = (int)i; return; }
			while(i < len && (line[i] == ' ' || line[i] == '\t')) i++;
			f++;
		}
		*out_start = *out_end = (int)len;
		return;
	}
	f = 1;
	size_t s = 0;
	for(i = 0; i <= len; i++) {
		if(i == len || line[i] == g_delim) {
			if(f == field) { *out_start = (int)s; *out_end = (int)i; return; }
			f++;
			s = i + 1;
		}
	}
	*out_start = *out_end = (int)len;
}

static void extract_key(const char* line, const Key* k, const char** out, size_t* out_len) {
	size_t len = strlen(line);
	size_t start = 0, end = len;
	int f1 = k->start_field > 0 ? k->start_field : 1;
	int s1, e1;
	split_field(line, f1, &s1, &e1);
	start = (size_t)s1;
	if(k->start_char > 0) {
		start += (size_t)(k->start_char - 1);
		if(start > (size_t)e1) start = (size_t)e1;
	}
	if(k->has_end && k->end_field > 0) {
		int s2, e2;
		split_field(line, k->end_field, &s2, &e2);
		end = (size_t)e2;
		if(k->end_char > 0) {
			end = (size_t)s2 + (size_t)k->end_char;
			if(end > (size_t)e2) end = (size_t)e2;
		}
	}
	if(end < start) end = start;
	if(end > len) end = len;
	*out = line + start;
	*out_len = end - start;
}

static int cmp_chars(const char* a, size_t alen, const char* b, size_t blen,
		int fold, int dict, int ignore_nonprint) {
	size_t ia = 0, ib = 0;
	for(;;) {
		while(ia < alen) {
			unsigned char c = (unsigned char)a[ia];
			if(dict && !(isalnum(c) || isblank(c))) { ia++; continue; }
			if(ignore_nonprint && !isprint(c)) { ia++; continue; }
			break;
		}
		while(ib < blen) {
			unsigned char c = (unsigned char)b[ib];
			if(dict && !(isalnum(c) || isblank(c))) { ib++; continue; }
			if(ignore_nonprint && !isprint(c)) { ib++; continue; }
			break;
		}
		if(ia >= alen && ib >= blen) return 0;
		if(ia >= alen) return -1;
		if(ib >= blen) return 1;
		int ca = (unsigned char)a[ia++];
		int cb = (unsigned char)b[ib++];
		if(fold) { ca = toupper(ca); cb = toupper(cb); }
		if(ca != cb) return ca < cb ? -1 : 1;
	}
}

static int cmp_numeric(const char* a, size_t alen, const char* b, size_t blen) {
	char* sa = ct_xstrndup(a, alen);
	char* sb = ct_xstrndup(b, blen);
	char* enda = NULL, *endb = NULL;
	double da = strtod(sa, &enda);
	double db = strtod(sb, &endb);
	if(enda == sa) da = 0;
	if(endb == sb) db = 0;
	free(sa); free(sb);
	if(da < db) return -1;
	if(da > db) return 1;
	return 0;
}

static int compare_key(const char* a, const char* b, const Key* k) {
	const char* pa; const char* pb;
	size_t la, lb;
	extract_key(a, k, &pa, &la);
	extract_key(b, k, &pb, &lb);
	int n = k->opt_n || g_n;
	int f = k->opt_f || g_f;
	int b_ignore = k->opt_b || g_b;
	int i_ignore = k->opt_i || g_i;
	int d_ignore = k->opt_d || g_d;
	if(b_ignore) {
		while(la > 0 && isblank((unsigned char)*pa)) { pa++; la--; }
		while(lb > 0 && isblank((unsigned char)*pb)) { pb++; lb--; }
	}
	int r;
	if(n) r = cmp_numeric(pa, la, pb, lb);
	else r = cmp_chars(pa, la, pb, lb, f, d_ignore, i_ignore);
	if(k->opt_r || g_r) r = -r;
	return r;
}

static int compare_lines(const char* a, const char* b) {
	int i;
	if(g_nkeys == 0) {
		Key k;
		memset(&k, 0, sizeof(k));
		k.start_field = 1;
		int r = compare_key(a, b, &k);
		if(r != 0) return r;
		if(g_stable) return 0;
		int rr = strcmp(a, b);
		return g_r ? -rr : rr;
	}
	for(i = 0; i < g_nkeys; i++) {
		int r = compare_key(a, b, &g_keys[i]);
		if(r != 0) return r;
	}
	if(g_stable) return 0;
	return strcmp(a, b);
}

static void merge_sort(char** v, char** tmp, int lo, int hi) {
	if(hi - lo <= 1) return;
	int mid = lo + (hi - lo) / 2;
	merge_sort(v, tmp, lo, mid);
	merge_sort(v, tmp, mid, hi);
	int i = lo, j = mid, k = lo;
	while(i < mid && j < hi) {
		if(compare_lines(v[i], v[j]) <= 0)
			tmp[k++] = v[i++];
		else
			tmp[k++] = v[j++];
	}
	while(i < mid) tmp[k++] = v[i++];
	while(j < hi) tmp[k++] = v[j++];
	for(i = lo; i < hi; i++) v[i] = tmp[i];
}

static int read_records(FILE* fp, char sep, char*** out, int* count, int* cap) {
	CtBuf b;
	ct_buf_init(&b);
	int c;
	int got = 0;
	while((c = fgetc(fp)) != EOF) {
		if(c == sep) {
			ct_buf_addc(&b, 0);
			/* remove trailing NUL from length, copy string */
			if(*count == *cap) {
				*cap = *cap == 0 ? 256 : *cap * 2;
				*out = (char**)ct_xrealloc(*out, (size_t)(*cap) * sizeof(char*));
			}
			(*out)[(*count)++] = ct_xstrdup(b.data);
			b.len = 0;
			got = 0;
		}
		else {
			ct_buf_addc(&b, (char)c);
			got = 1;
		}
	}
	if(got) {
		ct_buf_addc(&b, 0);
		if(*count == *cap) {
			*cap = *cap == 0 ? 256 : *cap * 2;
			*out = (char**)ct_xrealloc(*out, (size_t)(*cap) * sizeof(char*));
		}
		(*out)[(*count)++] = ct_xstrdup(b.data);
	}
	ct_buf_free(&b);
	return 0;
}

int main(int argc, char** argv) {
	const char* outfile = NULL;
	int check = 0, check_quiet = 0;
	char sep = '\n';
	int i;
	const char** files = (const char**)ct_xcalloc((size_t)argc + 1, sizeof(char*));
	int nfiles = 0;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) files[nfiles++] = argv[i];
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("sort (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--ignore-leading-blanks") == 0) { g_b = 1; continue; }
		if(strcmp(a, "--dictionary-order") == 0) { g_d = 1; continue; }
		if(strcmp(a, "--ignore-case") == 0) { g_f = 1; continue; }
		if(strcmp(a, "--ignore-nonprinting") == 0) { g_i = 1; continue; }
		if(strcmp(a, "--numeric-sort") == 0) { g_n = 1; continue; }
		if(strcmp(a, "--reverse") == 0) { g_r = 1; continue; }
		if(strcmp(a, "--stable") == 0) { g_stable = 1; continue; }
		if(strcmp(a, "--unique") == 0) { g_unique = 1; continue; }
		if(strcmp(a, "--merge") == 0) continue;
		if(strcmp(a, "--check") == 0) { check = 1; continue; }
		if(strcmp(a, "--zero-terminated") == 0) { sep = '\0'; continue; }
		if(strncmp(a, "--output=", 9) == 0) { outfile = a + 9; continue; }
		if(strcmp(a, "--output") == 0) { if(++i >= argc) { fprintf(stderr, "%s: option requires an argument\n", prog); return 2; } outfile = argv[i]; continue; }
		if(strncmp(a, "--field-separator=", 18) == 0) {
			const char* v = a + 18;
			if(v[0] == '\\' && v[1] == 't' && v[2] == 0) g_delim = '\t';
			else if(v[0]) g_delim = v[0];
			g_have_delim = 1;
			continue;
		}
		if(strcmp(a, "--field-separator") == 0 || strcmp(a, "-t") == 0) {
			if(++i >= argc) { fprintf(stderr, "%s: option requires an argument\n", prog); return 2; }
			const char* v = argv[i];
			if(v[0] == '\\' && v[1] == 't' && v[2] == 0) g_delim = '\t';
			else if(v[0]) g_delim = v[0];
			g_have_delim = 1;
			continue;
		}
		if(strncmp(a, "--key=", 6) == 0) {
			if(parse_keydef(a + 6) != 0) { fprintf(stderr, "%s: invalid key definition '%s'\n", prog, a + 6); return 2; }
			continue;
		}
		if(strcmp(a, "--key") == 0 || strcmp(a, "-k") == 0) {
			if(++i >= argc) { fprintf(stderr, "%s: option requires an argument\n", prog); return 2; }
			if(parse_keydef(argv[i]) != 0) { fprintf(stderr, "%s: invalid key definition '%s'\n", prog, argv[i]); return 2; }
			continue;
		}
		if(a[0] == '-' && a[1] != 0) {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == 'b') g_b = 1;
				else if(c == 'd') g_d = 1;
				else if(c == 'f') g_f = 1;
				else if(c == 'i') g_i = 1;
				else if(c == 'n') g_n = 1;
				else if(c == 'r') g_r = 1;
				else if(c == 's') g_stable = 1;
				else if(c == 'u') g_unique = 1;
				else if(c == 'm') { /* merge: same output as sort */ }
				else if(c == 'c') check = 1;
				else if(c == 'C') { check = 1; check_quiet = 1; }
				else if(c == 'z') sep = '\0';
				else if(c == 'k' || c == 't' || c == 'o') {
					const char* val;
					if(*p) { val = p; p += strlen(p); }
					else {
						if(++i >= argc) { fprintf(stderr, "%s: option requires an argument -- '%c'\n", prog, c); return 2; }
						val = argv[i];
					}
					if(c == 'o') { outfile = val; continue; }
					if(c == 't') {
						if(val[0] == '\\' && val[1] == 't' && val[2] == 0) g_delim = '\t';
						else if(val[0]) g_delim = val[0];
						g_have_delim = 1;
						continue;
					}
					if(parse_keydef(val) != 0) { fprintf(stderr, "%s: invalid key definition '%s'\n", prog, val); return 2; }
				}
				else {
					fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c);
					usage(stderr);
					return 2;
				}
			}
			continue;
		}
		files[nfiles++] = a;
	}

	char** lines = NULL;
	int count = 0, cap = 0;
	if(nfiles == 0) {
		if(read_records(stdin, sep, &lines, &count, &cap) != 0) return 2;
	}
	else {
		for(i = 0; i < nfiles; i++) {
			FILE* fp = stdin;
			if(strcmp(files[i], "-") != 0) {
				fp = fopen(files[i], "rb");
				if(fp == NULL) {
					fprintf(stderr, "%s: %s: %s\n", prog, files[i], strerror(errno));
					return 2;
				}
			}
			read_records(fp, sep, &lines, &count, &cap);
			if(fp != stdin) fclose(fp);
		}
	}

	if(check) {
		int bad = -1;
		for(i = 1; i < count; i++) {
			if(compare_lines(lines[i - 1], lines[i]) > 0) { bad = i; break; }
		}
		if(bad >= 0) {
			if(!check_quiet)
				fprintf(stderr, "%s: %s:%d: disorder: %s\n", prog, nfiles > 0 ? files[0] : "-", bad + 1, lines[bad]);
			return 1;
		}
		return 0;
	}

	if(count > 1) {
		char** tmp = (char**)ct_xmalloc((size_t)count * sizeof(char*));
		merge_sort(lines, tmp, 0, count);
		free(tmp);
	}

	FILE* out = stdout;
	if(outfile != NULL) {
		if(strcmp(outfile, "-") != 0) {
			out = fopen(outfile, "wb");
			if(out == NULL) {
				fprintf(stderr, "%s: %s: %s\n", prog, outfile, strerror(errno));
				return 2;
			}
		}
	}
	for(i = 0; i < count; i++) {
		if(g_unique && i > 0 && compare_lines(lines[i - 1], lines[i]) == 0)
			continue;
		fwrite(lines[i], 1, strlen(lines[i]), out);
		fputc(sep == '\0' ? '\0' : '\n', out);
	}
	if(out != stdout) fclose(out);
	free(lines);
	free(files);
	free(g_keys);
	return 0;
}
