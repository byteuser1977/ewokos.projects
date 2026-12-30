/* tr - translate or delete characters.
   Supports -c/-C complement, -d delete, -s squeeze, -t truncate and
   POSIX character classes/ranges/escapes in SET operands. */
#include <clitools.h>
#include <ctype.h>

static const char* prog = "tr";

static void usage(FILE* out) {
	fprintf(out, "Usage: tr [OPTION]... SET1 [SET2]\n");
	fprintf(out, "Translate, squeeze, and/or delete characters from standard input.\n");
	fprintf(out, "  -c, -C, --complement    use the complement of SET1\n");
	fprintf(out, "  -d, --delete            delete characters in SET1\n");
	fprintf(out, "  -s, --squeeze-repeats   replace adjacent repeated characters with one\n");
	fprintf(out, "  -t, --truncate-set1     first truncate SET1 to length of SET2\n");
}

typedef struct {
	unsigned char* v;
	size_t n;
	size_t cap;
} ByteSet;

static void bs_add(ByteSet* s, unsigned char c) {
	if(s->n == s->cap) {
		s->cap = s->cap == 0 ? 256 : s->cap * 2;
		s->v = (unsigned char*)ct_xrealloc(s->v, s->cap);
	}
	s->v[s->n++] = c;
}

static int class_add(ByteSet* s, const char* name, size_t len) {
	int c;
	int added = 0;
	for(c = 0; c < 256; c++) {
		int uc = (unsigned char)c;
		int match = 0;
		if(len == 5 && strncmp(name, "alpha", 5) == 0) match = isalpha(uc);
		else if(len == 5 && strncmp(name, "digit", 5) == 0) match = isdigit(uc);
		else if(len == 5 && strncmp(name, "alnum", 5) == 0) match = isalnum(uc);
		else if(len == 5 && strncmp(name, "space", 5) == 0) match = isspace(uc);
		else if(len == 5 && strncmp(name, "upper", 5) == 0) match = isupper(uc);
		else if(len == 5 && strncmp(name, "lower", 5) == 0) match = islower(uc);
		else if(len == 5 && strncmp(name, "punct", 5) == 0) match = ispunct(uc);
		else if(len == 5 && strncmp(name, "print", 5) == 0) match = isprint(uc);
		else if(len == 5 && strncmp(name, "graph", 5) == 0) match = isgraph(uc);
		else if(len == 5 && strncmp(name, "cntrl", 5) == 0) match = iscntrl(uc);
		else if(len == 5 && strncmp(name, "blank", 5) == 0) match = isblank(uc);
		else if(len == 6 && strncmp(name, "xdigit", 6) == 0) match = isxdigit(uc);
		else return -1;
		if(match) { bs_add(s, (unsigned char)c); added = 1; }
	}
	return added ? 0 : 0;
}

/* Parse a single (possibly escaped) byte at *pp, advancing *pp. */
static int parse_char(const char** pp) {
	const char* p = *pp;
	if(*p == 0) return -1;
	if(*p != '\\') {
		(*pp)++;
		return (unsigned char)*p;
	}
	p++;
	if(*p == 0) { *pp = p; return '\\'; }
	if(*p >= '0' && *p <= '7') {
		int v = 0;
		int n = 0;
		while(n < 3 && *p >= '0' && *p <= '7') {
			v = v * 8 + (*p - '0');
			p++; n++;
		}
		*pp = p;
		return v & 0xff;
	}
	int c;
	switch(*p) {
		case 'a': c = '\a'; break;
		case 'b': c = '\b'; break;
		case 'f': c = '\f'; break;
		case 'n': c = '\n'; break;
		case 'r': c = '\r'; break;
		case 't': c = '\t'; break;
		case 'v': c = '\v'; break;
		case '\\': c = '\\'; break;
		default: c = (unsigned char)*p; break;
	}
	*pp = p + 1;
	return c;
}

static void parse_set(const char* str, ByteSet* out, int is_set2) {
	const char* p = str;
	while(*p) {
		if(*p == '[' && p[1] == ':') {
			const char* q = strstr(p + 2, ":]");
			if(q != NULL) {
				class_add(out, p + 2, (size_t)(q - (p + 2)));
				p = q + 2;
				continue;
			}
		}
		if(*p == '[' && p[1] == '=') {
			const char* q = strstr(p + 2, "=]");
			if(q != NULL && q > p + 2) {
				bs_add(out, (unsigned char)p[2]);
				p = q + 2;
				continue;
			}
		}
		if(*p == '[') {
			/* [c*n] repeat syntax */
			const char* q = p + 1;
			const char* star = strchr(q, '*');
			if(star != NULL && star[1] != 0) {
				char* endp;
				long count = strtol(star + 1, &endp, 10);
				if(endp > star + 1 && endp[0] == ']' && endp[1] == 0 && count >= 0 && count < 65536) {
					unsigned char ch = (unsigned char)q[0];
					long i;
					for(i = 0; i < count; i++) bs_add(out, ch);
					p = endp + 1;
					continue;
				}
			}
		}
		const char* save = p;
		int c1 = parse_char(&p);
		if(c1 < 0) break;
		if(*p == '-' && p[1] != 0) {
			const char* rsave = p;
			p++;
			int c2 = parse_char(&p);
			if(c2 >= 0) {
				int c;
				if(c1 <= c2) {
					for(c = c1; c <= c2; c++) bs_add(out, (unsigned char)c);
				}
				else {
					/* GNU tr treats reversed ranges as empty or literal; keep endpoints */
					bs_add(out, (unsigned char)c1);
					bs_add(out, (unsigned char)'-');
					bs_add(out, (unsigned char)c2);
				}
				continue;
			}
			p = rsave;
		}
		(void)save;
		(void)is_set2;
		bs_add(out, (unsigned char)c1);
	}
}

static void complement_set(ByteSet* s) {
	unsigned char used[256];
	memset(used, 0, sizeof(used));
	size_t i;
	for(i = 0; i < s->n; i++) used[s->v[i]] = 1;
	s->n = 0;
	int c;
	for(c = 0; c < 256; c++)
		if(!used[c]) bs_add(s, (unsigned char)c);
}

int main(int argc, char** argv) {
	int complement = 0, del = 0, squeeze = 0, truncate = 0;
	const char* sets[2] = {NULL, NULL};
	int nsets = 0;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) {
				if(nsets < 2) sets[nsets++] = argv[i];
				else { fprintf(stderr, "%s: extra operand '%s'\n", prog, argv[i]); return 1; }
			}
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("tr (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--complement") == 0) { complement = 1; continue; }
		if(strcmp(a, "--delete") == 0) { del = 1; continue; }
		if(strcmp(a, "--squeeze-repeats") == 0) { squeeze = 1; continue; }
		if(strcmp(a, "--truncate-set1") == 0) { truncate = 1; continue; }
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			int ok = 1;
			while(*p) {
				if(*p == 'c' || *p == 'C') complement = 1;
				else if(*p == 'd') del = 1;
				else if(*p == 's') squeeze = 1;
				else if(*p == 't') truncate = 1;
				else { ok = 0; break; }
				p++;
			}
			if(!ok) { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, *p); usage(stderr); return 1; }
			continue;
		}
		if(nsets < 2) sets[nsets++] = a;
		else { fprintf(stderr, "%s: extra operand '%s'\n", prog, a); return 1; }
	}
	if(nsets < 1) { fprintf(stderr, "%s: missing operand\n", prog); usage(stderr); return 1; }
	if(del && nsets > 1) { fprintf(stderr, "%s: extra operand\n", prog); return 1; }
	if(!del && !squeeze && nsets < 2) { fprintf(stderr, "%s: missing operand\n", prog); return 1; }

	ByteSet s1 = {NULL, 0, 0}, s2 = {NULL, 0, 0};
	parse_set(sets[0], &s1, 0);
	if(complement) complement_set(&s1);
	if(nsets > 1) parse_set(sets[1], &s2, 1);

	unsigned char map[256];
	unsigned char to[256];
	unsigned char is_squeeze[256];
	int c;
	for(c = 0; c < 256; c++) { map[c] = 0; to[c] = (unsigned char)c; is_squeeze[c] = 0; }
	if(del) {
		size_t k;
		for(k = 0; k < s1.n; k++) map[s1.v[k]] = 1;
	}
	else {
		size_t limit = s1.n;
		if(truncate && limit > s2.n) limit = s2.n;
		size_t k;
		for(k = 0; k < limit; k++) {
			unsigned char dst = s2.n > 0 ? s2.v[k < s2.n ? k : s2.n - 1] : s1.v[k];
			if(s2.n > 0) { map[s1.v[k]] = 1; to[s1.v[k]] = dst; }
		}
		if(squeeze) {
			ByteSet* sq = nsets > 1 && s2.n > 0 ? &s2 : &s1;
			for(k = 0; k < sq->n; k++) is_squeeze[sq->v[k]] = 1;
		}
	}

	int prev = -1;
	while((c = fgetc(stdin)) != EOF) {
		unsigned char uc = (unsigned char)c;
		if(del && map[uc])
			continue;
		if(!del && map[uc])
			uc = to[uc];
		if(squeeze && (int)uc == prev && is_squeeze[uc])
			continue;
		if(fputc((int)uc, stdout) == EOF) {
			fprintf(stderr, "%s: write error: %s\n", prog, strerror(errno));
			return 1;
		}
		prev = (int)uc;
	}
	free(s1.v);
	free(s2.v);
	return ferror(stdin) ? 1 : 0;
}
