/* diff - compare files line by line.
   Supports normal, unified (-u/-U), context (-c/-C), -q, -s, -i, -w, -b. */
#include <clitools.h>
#include <ctype.h>

static const char* prog = "diff";

static void usage(FILE* out) {
	fprintf(out, "Usage: diff [OPTION]... FILES\n");
	fprintf(out, "Compare FILES line by line.\n");
	fprintf(out, "  -i, --ignore-case            ignore case differences\n");
	fprintf(out, "  -w, --ignore-all-space       ignore all white space\n");
	fprintf(out, "  -b, --ignore-space-change    ignore changes in the amount of white space\n");
	fprintf(out, "  -B, --ignore-blank-lines     ignore changes where lines are all blank\n");
	fprintf(out, "  -q, --brief                  report only when files differ\n");
	fprintf(out, "  -s, --report-identical-files report when two files are the same\n");
	fprintf(out, "  -u, -U NUM, --unified[=NUM]  output NUM (default 3) lines of unified context\n");
	fprintf(out, "  -c, -C NUM, --context[=NUM]  output NUM (default 3) lines of copied context\n");
	fprintf(out, "      --label=LABEL            use LABEL instead of file name\n");
}

typedef struct {
	char* text;
	int has_nl;
} Line;

typedef struct {
	Line* v;
	int n;
	int cap;
} Lines;

static void lines_add(Lines* L, char* raw, size_t len) {
	if(L->n == L->cap) {
		L->cap = L->cap == 0 ? 128 : L->cap * 2;
		L->v = (Line*)ct_xrealloc(L->v, (size_t)L->cap * sizeof(Line));
	}
	Line ln;
	ln.has_nl = len > 0 && raw[len - 1] == '\n';
	ln.text = (char*)ct_xmalloc(len + 1);
	memcpy(ln.text, raw, len);
	ln.text[len] = 0;
	if(ln.has_nl) {
		ln.text[len - 1] = 0;
		if(len >= 2 && ln.text[len - 2] == '\r') ln.text[len - 2] = 0;
	}
	L->v[L->n++] = ln;
}

static void read_lines(FILE* fp, Lines* L) {
	char* raw;
	size_t len;
	while((raw = ct_readline(fp, &len)) != NULL) {
		lines_add(L, raw, len);
		free(raw);
	}
}

static int line_is_blank(const char* s) {
	while(*s) {
		if(!isspace((unsigned char)*s)) return 0;
		s++;
	}
	return 1;
}

static void filter_blank_lines(Lines* L) {
	int w = 0, i;
	for(i = 0; i < L->n; i++) {
		if(line_is_blank(L->v[i].text)) free(L->v[i].text);
		else L->v[w++] = L->v[i];
	}
	L->n = w;
}

static int opt_i = 0, opt_w = 0, opt_b = 0, opt_B = 0;
static const char* labels[2] = {NULL, NULL};

static char* normalize(const char* s) {
	CtBuf b;
	ct_buf_init(&b);
	const char* p = s;
	if(opt_w) {
		while(*p) {
			if(!isspace((unsigned char)*p))
				ct_buf_addc(&b, (char)(opt_i ? tolower((unsigned char)*p) : (unsigned char)*p));
			p++;
		}
	}
	else if(opt_b) {
		int in_ws = 0;
		while(*p) {
			if(isspace((unsigned char)*p)) {
				if(!in_ws) ct_buf_addc(&b, ' ');
				in_ws = 1;
			}
			else {
				ct_buf_addc(&b, (char)(opt_i ? tolower((unsigned char)*p) : (unsigned char)*p));
				in_ws = 0;
			}
			p++;
		}
		while(b.len > 0 && b.data[b.len - 1] == ' ')
			b.data[--b.len] = 0;
	}
	else {
		char* out = ct_xstrdup(s);
		if(opt_i) {
			char* q = out;
			while(*q) { *q = (char)tolower((unsigned char)*q); q++; }
		}
		ct_buf_free(&b);
		return out;
	}
	return b.data;
}

static int lines_equal(const char* a, const char* b) {
	char* na = normalize(a);
	char* nb = normalize(b);
	int r = strcmp(na, nb) == 0;
	free(na); free(nb);
	return r;
}

typedef struct {
	char type; /* ' ', '-', '+' */
	int ai;    /* index in A or -1 */
	int bi;    /* index in B or -1 */
	int eq;    /* equal after ignores */
} Op;

typedef struct {
	Op* v;
	int n, cap;
} Ops;

static void ops_add(Ops* o, char type, int ai, int bi) {
	if(o->n == o->cap) {
		o->cap = o->cap == 0 ? 256 : o->cap * 2;
		o->v = (Op*)ct_xrealloc(o->v, (size_t)o->cap * sizeof(Op));
	}
	o->v[o->n].type = type;
	o->v[o->n].ai = ai;
	o->v[o->n].bi = bi;
	o->v[o->n].eq = 0;
	o->n++;
}

static void build_ops(const Lines* A, const Lines* B, Ops* ops) {
	int n = A->n, m = B->n;
	size_t cells = (size_t)(n + 1) * (size_t)(m + 1);
	int* dp = (int*)ct_xcalloc(cells, sizeof(int));
	int i, j;
	for(i = n - 1; i >= 0; i--) {
		for(j = m - 1; j >= 0; j--) {
			if(lines_equal(A->v[i].text, B->v[j].text))
				dp[(size_t)i * (m + 1) + j] = dp[(size_t)(i + 1) * (m + 1) + (j + 1)] + 1;
			else {
				int a = dp[(size_t)(i + 1) * (m + 1) + j];
				int b = dp[(size_t)i * (m + 1) + (j + 1)];
				dp[(size_t)i * (m + 1) + j] = a > b ? a : b;
			}
		}
	}
	i = 0; j = 0;
	while(i < n || j < m) {
		if(i < n && j < m && lines_equal(A->v[i].text, B->v[j].text)) {
			ops_add(ops, ' ', i, j);
			i++; j++;
		}
		else if(j < m && (i == n || dp[(size_t)i * (m + 1) + (j + 1)] > dp[(size_t)(i + 1) * (m + 1) + j])) {
			ops_add(ops, '+', -1, j);
			j++;
		}
		else {
			ops_add(ops, '-', i, -1);
			i++;
		}
	}
	free(dp);
}

static void print_no_nl(const Line* ln, const char* prefix) {
	if(prefix) fputs(prefix, stdout);
	fputs(ln->text, stdout);
	fputc('\n', stdout);
	if(!ln->has_nl)
		printf("\\ No newline at end of file\n");
}

static void output_normal(const Lines* A, const Lines* B, const Ops* ops) {
	int i = 0;
	int apos = 1, bpos = 1;
	while(i < ops->n) {
		if(ops->v[i].type == ' ') { apos++; bpos++; i++; continue; }
		int start = i;
		while(i < ops->n && ops->v[i].type != ' ') i++;
		int a1 = apos, b1 = bpos;
		int adel = 0, bins = 0;
		int k;
		for(k = start; k < i; k++) {
			if(ops->v[k].type == '-') adel++;
			else if(ops->v[k].type == '+') bins++;
		}
		if(adel > 0 && bins > 0) {
			if(adel == 1) printf("%d", a1); else printf("%d,%d", a1, a1 + adel - 1);
			printf("c");
			if(bins == 1) printf("%d\n", b1); else printf("%d,%d\n", b1, b1 + bins - 1);
		}
		else if(adel > 0) {
			if(adel == 1) printf("%d", a1); else printf("%d,%d", a1, a1 + adel - 1);
			printf("d%d\n", b1 - 1);
		}
		else {
			printf("%da", a1 - 1);
			if(bins == 1) printf("%d\n", b1); else printf("%d,%d\n", b1, b1 + bins - 1);
		}
		for(k = start; k < i; k++) {
			if(ops->v[k].type == '-') print_no_nl(&A->v[ops->v[k].ai], "< ");
		}
		if(adel > 0 && bins > 0) printf("---\n");
		for(k = start; k < i; k++) {
			if(ops->v[k].type == '+') print_no_nl(&B->v[ops->v[k].bi], "> ");
		}
		apos += adel;
		bpos += bins;
	}
}

typedef struct {
	int s, e;
} Hunk;

static void compute_hunks(const Ops* ops, int ctx, Hunk** out, int* count) {
	int i;
	int* changes = (int*)ct_xmalloc((size_t)(ops->n + 1) * sizeof(int));
	int nc = 0;
	for(i = 0; i < ops->n; i++) {
		if(ops->v[i].type != ' ') changes[nc++] = i;
	}
	Hunk* hs = NULL;
	int nh = 0;
	int k = 0;
	while(k < nc) {
		int start = changes[k] - ctx;
		if(start < 0) start = 0;
		int end = changes[k] + ctx;
		int last = changes[k];
		int k2 = k + 1;
		while(k2 < nc) {
			int ns = changes[k2] - ctx;
			if(ns <= end + 1) {
				end = changes[k2] + ctx;
				last = changes[k2];
				k2++;
			}
			else break;
		}
		(void)last;
		if(end >= ops->n) end = ops->n - 1;
		hs = (Hunk*)ct_xrealloc(hs, (size_t)(nh + 1) * sizeof(Hunk));
		hs[nh].s = start;
		hs[nh].e = end;
		nh++;
		k = k2;
	}
	free(changes);
	*out = hs;
	*count = nh;
}

static void output_unified(const Lines* A, const Lines* B, const Ops* ops,
		const char* nameA, const char* nameB, int ctx) {
	Hunk* hs; int nh;
	compute_hunks(ops, ctx, &hs, &nh);
	if(nh == 0) { free(hs); return; }
	printf("--- %s\n+++ %s\n", nameA, nameB);
	/* line positions before each op index */
	int* apos = (int*)ct_xmalloc((size_t)(ops->n + 1) * sizeof(int));
	int* bpos = (int*)ct_xmalloc((size_t)(ops->n + 1) * sizeof(int));
	int i;
	int a = 1, b = 1;
	for(i = 0; i <= ops->n; i++) {
		apos[i] = a; bpos[i] = b;
		if(i < ops->n) {
			if(ops->v[i].type == ' ' || ops->v[i].type == '-') a++;
			if(ops->v[i].type == ' ' || ops->v[i].type == '+') b++;
		}
	}
	int h;
	for(h = 0; h < nh; h++) {
		int s = hs[h].s, e = hs[h].e;
		int ac = 0, bc = 0, k;
		for(k = s; k <= e; k++) {
			if(ops->v[k].type != '+') ac++;
			if(ops->v[k].type != '-') bc++;
		}
		int astart = ac > 0 ? apos[s] : apos[s] - 1;
		int bstart = bc > 0 ? bpos[s] : bpos[s] - 1;
		printf("@@ -");
		if(ac == 1) printf("%d", astart);
		else printf("%d,%d", astart, ac);
		printf(" +");
		if(bc == 1) printf("%d", bstart);
		else printf("%d,%d", bstart, bc);
		printf(" @@\n");
		for(k = s; k <= e; k++) {
			Op* op = &ops->v[k];
			if(op->type == ' ') {
				fputs(" ", stdout);
				print_no_nl(&A->v[op->ai], NULL);
			}
			else if(op->type == '-') {
				fputs("-", stdout);
				print_no_nl(&A->v[op->ai], NULL);
			}
			else {
				fputs("+", stdout);
				print_no_nl(&B->v[op->bi], NULL);
			}
		}
	}
	free(apos); free(bpos); free(hs);
}

static void output_context(const Lines* A, const Lines* B, const Ops* ops,
		const char* nameA, const char* nameB, int ctx) {
	Hunk* hs; int nh;
	compute_hunks(ops, ctx, &hs, &nh);
	if(nh == 0) { free(hs); return; }
	printf("*** %s\n--- %s\n", nameA, nameB);
	int* apos = (int*)ct_xmalloc((size_t)(ops->n + 1) * sizeof(int));
	int* bpos = (int*)ct_xmalloc((size_t)(ops->n + 1) * sizeof(int));
	int i, a = 1, b = 1;
	for(i = 0; i <= ops->n; i++) {
		apos[i] = a; bpos[i] = b;
		if(i < ops->n) {
			if(ops->v[i].type == ' ' || ops->v[i].type == '-') a++;
			if(ops->v[i].type == ' ' || ops->v[i].type == '+') b++;
		}
	}
	int h;
	for(h = 0; h < nh; h++) {
		int s = hs[h].s, e = hs[h].e;
		printf("***************\n");
		int ac = 0, bc = 0, k;
		for(k = s; k <= e; k++) {
			if(ops->v[k].type != '+') ac++;
			if(ops->v[k].type != '-') bc++;
		}
		int astart = ac > 0 ? apos[s] : 0;
		int aend = ac > 0 ? apos[s] + ac - 1 : 0;
		int bstart = bc > 0 ? bpos[s] : 0;
		int bend = bc > 0 ? bpos[s] + bc - 1 : 0;
		printf("*** %d,%d ****\n", astart, aend);
		for(k = s; k <= e; k++) {
			if(ops->v[k].type == ' ') {
				fputs("  ", stdout);
				print_no_nl(&A->v[ops->v[k].ai], NULL);
			}
		}
		int any_del = 0, any_ins = 0;
		for(k = s; k <= e; k++) { if(ops->v[k].type == '-') any_del = 1; if(ops->v[k].type == '+') any_ins = 1; }
		/* print changed lines: simplify: '-' lines prefixed ! if both sides changed else - */
		for(k = s; k <= e; k++) {
			if(ops->v[k].type == '-') {
				fputs(any_ins ? "! " : "- ", stdout);
				print_no_nl(&A->v[ops->v[k].ai], NULL);
			}
		}
		printf("--- %d,%d ----\n", bstart, bend);
		for(k = s; k <= e; k++) {
			if(ops->v[k].type == ' ') {
				fputs("  ", stdout);
				print_no_nl(&B->v[ops->v[k].bi], NULL);
			}
		}
		for(k = s; k <= e; k++) {
			if(ops->v[k].type == '+') {
				fputs(any_del ? "! " : "+ ", stdout);
				print_no_nl(&B->v[ops->v[k].bi], NULL);
			}
		}
		(void)any_del;
	}
	free(apos); free(bpos); free(hs);
}

int main(int argc, char** argv) {
	int mode = 0; /* 0 normal, 1 unified, 2 context */
	int ctx = 3;
	int brief = 0, report_same = 0;
	const char* files[2] = {NULL, NULL};
	int nf = 0;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) {
				if(nf < 2) files[nf++] = argv[i];
				else { fprintf(stderr, "%s: extra operand '%s'\n", prog, argv[i]); return 2; }
			}
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("diff (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--brief") == 0) { brief = 1; continue; }
		if(strcmp(a, "--report-identical-files") == 0) { report_same = 1; continue; }
		if(strcmp(a, "--ignore-case") == 0) { opt_i = 1; continue; }
		if(strcmp(a, "--ignore-all-space") == 0) { opt_w = 1; continue; }
		if(strcmp(a, "--ignore-space-change") == 0) { opt_b = 1; continue; }
		if(strcmp(a, "--ignore-blank-lines") == 0) { opt_B = 1; continue; }
		if(strcmp(a, "--unified") == 0) { mode = 1; continue; }
		if(strncmp(a, "--unified=", 10) == 0) { mode = 1; ctx = atoi(a + 10); continue; }
		if(strcmp(a, "--context") == 0) { mode = 2; continue; }
		if(strncmp(a, "--context=", 10) == 0) { mode = 2; ctx = atoi(a + 10); continue; }
		if(strcmp(a, "--normal") == 0) { mode = 0; continue; }
		if(strncmp(a, "--label=", 8) == 0) {
			if(labels[0] == NULL) labels[0] = a + 8;
			else labels[1] = a + 8;
			continue;
		}
		if(strcmp(a, "--label") == 0) {
			if(++i >= argc) { fprintf(stderr, "%s: option requires an argument\n", prog); return 2; }
			if(labels[0] == NULL) labels[0] = argv[i];
			else labels[1] = argv[i];
			continue;
		}
		if(a[0] == '-' && a[1] != 0) {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == 'q') brief = 1;
				else if(c == 's') report_same = 1;
				else if(c == 'i') opt_i = 1;
				else if(c == 'w') opt_w = 1;
				else if(c == 'b') opt_b = 1;
				else if(c == 'B') opt_B = 1;
				else if(c == 'u') mode = 1;
				else if(c == 'c') mode = 2;
				else if(c == 'U' || c == 'C') {
					mode = c == 'U' ? 1 : 2;
					const char* val;
					if(*p) { val = p; p += strlen(p); }
					else { if(++i >= argc) { fprintf(stderr, "%s: option requires an argument -- '%c'\n", prog, c); return 2; } val = argv[i]; }
					ctx = atoi(val);
					if(ctx < 0) ctx = 0;
				}
				else {
					fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c);
					usage(stderr);
					return 2;
				}
			}
			continue;
		}
		if(nf < 2) files[nf++] = a;
		else { fprintf(stderr, "%s: extra operand '%s'\n", prog, a); return 2; }
	}
	if(nf < 2) { fprintf(stderr, "%s: missing operand\n", prog); usage(stderr); return 2; }
	FILE* fa = stdin;
	FILE* fb = stdin;
	if(strcmp(files[0], "-") != 0) {
		fa = fopen(files[0], "r");
		if(fa == NULL) { fprintf(stderr, "%s: %s: %s\n", prog, files[0], strerror(errno)); return 2; }
	}
	if(strcmp(files[1], "-") != 0) {
		fb = fopen(files[1], "r");
		if(fb == NULL) { fprintf(stderr, "%s: %s: %s\n", prog, files[1], strerror(errno)); if(fa != stdin) fclose(fa); return 2; }
	}
	Lines A = {NULL, 0, 0}, B = {NULL, 0, 0};
	read_lines(fa, &A);
	read_lines(fb, &B);
	if(opt_B) {
		filter_blank_lines(&A);
		filter_blank_lines(&B);
	}

	Ops ops = {NULL, 0, 0};
	build_ops(&A, &B, &ops);
	int differs = 0;
	for(i = 0; i < ops.n; i++) if(ops.v[i].type != ' ') { differs = 1; break; }
	const char* nameA = labels[0] ? labels[0] : files[0];
	const char* nameB = labels[1] ? labels[1] : files[1];
	if(brief) {
		if(differs) printf("Files %s and %s differ\n", files[0], files[1]);
		else if(report_same) printf("Files %s and %s are identical\n", files[0], files[1]);
	}
	else if(differs) {
		if(mode == 1) output_unified(&A, &B, &ops, nameA, nameB, ctx);
		else if(mode == 2) output_context(&A, &B, &ops, nameA, nameB, ctx);
		else output_normal(&A, &B, &ops);
	}
	else if(report_same) {
		printf("Files %s and %s are identical\n", files[0], files[1]);
	}
	if(fa != stdin) fclose(fa);
	if(fb != stdin) fclose(fb);
	for(i = 0; i < A.n; i++) free(A.v[i].text);
	for(i = 0; i < B.n; i++) free(B.v[i].text);
	free(A.v); free(B.v); free(ops.v);
	return differs ? 1 : 0;
}
