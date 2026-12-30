/* xargs - build and execute command lines from standard input. */
#include <clitools.h>
#include <ctype.h>
#include <sys/wait.h>
#include <unistd.h>

static const char* prog = "xargs";

static void usage(FILE* out) {
	fprintf(out, "Usage: xargs [OPTION]... COMMAND [INITIAL-ARGS]...\n");
	fprintf(out, "Run COMMAND with arguments read from standard input.\n");
	fprintf(out, "  -0, --null            items separated by NUL\n");
	fprintf(out, "  -d, --delimiter=CHAR  items separated by CHAR\n");
	fprintf(out, "  -n, --max-args=MAX-ARGS  use at most MAX-ARGS arguments per command\n");
	fprintf(out, "  -L, --max-lines[=MAX-LINES] use at most MAX-LINES nonblank input lines per command\n");
	fprintf(out, "  -I, --replace[=R]     replace R in initial arguments with input items\n");
	fprintf(out, "  -r, --no-run-if-empty do not run command if input is empty\n");
	fprintf(out, "  -t, --verbose         print command before executing\n");
	fprintf(out, "  -s, --max-chars=MAX-CHARS limit command line length\n");
}

typedef struct {
	char** v;
	int n, cap;
} StrVec;

static void sv_push(StrVec* v, char* s) {
	if(v->n == v->cap) {
		v->cap = v->cap == 0 ? 64 : v->cap * 2;
		v->v = (char**)ct_xrealloc(v->v, (size_t)v->cap * sizeof(char*));
	}
	v->v[v->n++] = s;
}

static void sv_free(StrVec* v) {
	int i;
	for(i = 0; i < v->n; i++) free(v->v[i]);
	free(v->v);
	v->v = NULL; v->n = v->cap = 0;
}

typedef struct {
	char* data;
	size_t len;
} Item;

typedef struct {
	Item* v;
	int n, cap;
} ItemVec;

static void iv_push(ItemVec* v, char* s, size_t len) {
	if(v->n == v->cap) {
		v->cap = v->cap == 0 ? 64 : v->cap * 2;
		v->v = (Item*)ct_xrealloc(v->v, (size_t)v->cap * sizeof(Item));
	}
	v->v[v->n].data = s;
	v->v[v->n].len = len;
	v->n++;
}

static char* slurp_stdin(size_t* len) {
	size_t cap = 4096, n = 0;
	char* buf = (char*)ct_xmalloc(cap);
	int c;
	while((c = fgetc(stdin)) != EOF) {
		if(n + 1 >= cap) { cap *= 2; buf = (char*)ct_xrealloc(buf, cap); }
		buf[n++] = (char)c;
	}
	buf[n] = 0;
	*len = n;
	return buf;
}

static void parse_quoted_tokens(const char* p, size_t len, ItemVec* out) {
	CtBuf cur;
	ct_buf_init(&cur);
	int have = 0;
	int quote = 0;
	size_t i;
	for(i = 0; i < len; i++) {
		unsigned char c = (unsigned char)p[i];
		if(quote) {
			if(c == (unsigned char)quote) { quote = 0; continue; }
			if(quote == '"' && c == '\\' && i + 1 < len) {
				i++;
				ct_buf_addc(&cur, p[i]);
				have = 1;
				continue;
			}
			ct_buf_addc(&cur, (char)c);
			have = 1;
			continue;
		}
		if(c == '\'' || c == '"') { quote = (int)c; have = 1; continue; }
		if(c == '\\' && i + 1 < len) {
			i++;
			ct_buf_addc(&cur, p[i]);
			have = 1;
			continue;
		}
		if(isspace(c)) {
			if(have) {
				char* s = (char*)ct_xmalloc(cur.len + 1);
				memcpy(s, cur.data, cur.len); s[cur.len] = 0;
				iv_push(out, s, cur.len);
				cur.len = 0; have = 0;
			}
			continue;
		}
		ct_buf_addc(&cur, (char)c);
		have = 1;
	}
	if(have) {
		char* s = (char*)ct_xmalloc(cur.len + 1);
		memcpy(s, cur.data, cur.len); s[cur.len] = 0;
		iv_push(out, s, cur.len);
	}
	ct_buf_free(&cur);
}

static void parse_nul_items(const char* p, size_t len, ItemVec* out) {
	size_t start = 0;
	size_t i;
	for(i = 0; i <= len; i++) {
		if(i == len || p[i] == 0) {
			if(i == len && i == start) break;
			size_t l = i - start;
			char* s = (char*)ct_xmalloc(l + 1);
			memcpy(s, p + start, l); s[l] = 0;
			iv_push(out, s, l);
			start = i + 1;
		}
	}
}

static void parse_delim_items(const char* p, size_t len, char delim, ItemVec* out) {
	size_t start = 0;
	size_t i;
	for(i = 0; i <= len; i++) {
		if(i == len || p[i] == delim) {
			if(i == len && i == start) break;
			size_t l = i - start;
			char* s = (char*)ct_xmalloc(l + 1);
			memcpy(s, p + start, l); s[l] = 0;
			iv_push(out, s, l);
			start = i + 1;
		}
	}
}

static void parse_lines_default(const char* p, size_t len, ItemVec* out) {
	/* -L: each nonblank line becomes one item; trailing blanks trimmed */
	size_t i = 0;
	while(i < len) {
		size_t start = i;
		while(i < len && p[i] != '\n') i++;
		size_t end = i;
		if(i < len && p[i] == '\n') i++;
		/* trim trailing blanks */
		while(end > start && (p[end - 1] == ' ' || p[end - 1] == '\t' || p[end - 1] == '\r'))
			end--;
		size_t s = start;
		while(s < end && (p[s] == ' ' || p[s] == '\t')) s++;
		if(s >= end) continue; /* skip blank lines */
		char* str = (char*)ct_xmalloc(end - s + 1);
		memcpy(str, p + s, end - s); str[end - s] = 0;
		iv_push(out, str, end - s);
	}
}

static char* replace_all(const char* src, const char* pat, const char* rep) {
	CtBuf b;
	ct_buf_init(&b);
	size_t plen = strlen(pat);
	const char* p = src;
	if(plen == 0) { ct_buf_add(&b, src); return b.data; }
	while(*p) {
		const char* m = strstr(p, pat);
		if(m == NULL) { ct_buf_add(&b, p); break; }
		ct_buf_addn(&b, p, (size_t)(m - p));
		ct_buf_add(&b, rep);
		p = m + plen;
	}
	return b.data;
}

static int run_command(char** argv, int verbose, int* status_out) {
	if(verbose) {
		int i;
		for(i = 0; argv[i]; i++) {
			fprintf(stderr, "%s%s", i ? " " : "", argv[i]);
		}
		fprintf(stderr, "\n");
	}
	fflush(stdout);
	fflush(stderr);
	int pid = fork();
	if(pid < 0) {
		fprintf(stderr, "%s: fork: %s\n", prog, strerror(errno));
		return -1;
	}
	if(pid == 0) {
		execvp(argv[0], argv);
		fprintf(stderr, "%s: %s: %s\n", prog, argv[0], strerror(errno));
		exit(127);
	}
	int st = 0;
	waitpid((pid_t)pid, &st, 0);
	int code = WEXITSTATUS(st);
	if(status_out) *status_out = code;
	return code;
}

int main(int argc, char** argv) {
	int null_sep = 0;
	int have_delim = 0;
	char delim = 0;
	int max_args = 0;
	int max_lines = 0;
	const char* replace = NULL;
	int no_run_empty = 0;
	int verbose = 0;
	long max_chars = 131072;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) { i++; break; }
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("xargs (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--null") == 0) { null_sep = 1; continue; }
		if(strcmp(a, "--no-run-if-empty") == 0) { no_run_empty = 1; continue; }
		if(strcmp(a, "--verbose") == 0) { verbose = 1; continue; }
		if(strncmp(a, "--delimiter=", 12) == 0) { have_delim = 1; delim = a[12]; continue; }
		if(strcmp(a, "--delimiter") == 0) {
			if(++i >= argc) { fprintf(stderr, "%s: option requires an argument\n", prog); return 1; }
			have_delim = 1; delim = argv[i][0];
			if(delim == '\\' && argv[i][1] == 'n') delim = '\n';
			else if(delim == '\\' && argv[i][1] == 't') delim = '\t';
			else if(delim == '\\' && argv[i][1] == '0') delim = '\0';
			continue;
		}
		if(strncmp(a, "--max-args=", 11) == 0) { max_args = atoi(a + 11); continue; }
		if(strcmp(a, "--max-args") == 0) { if(++i >= argc) { fprintf(stderr, "%s: option requires an argument\n", prog); return 1; } max_args = atoi(argv[i]); continue; }
		if(strncmp(a, "--max-lines", 11) == 0) {
			max_lines = a[11] == '=' ? atoi(a + 12) : 1;
			continue;
		}
		if(strcmp(a, "--max-lines") == 0) { max_lines = 1; continue; }
		if(strncmp(a, "--replace=", 10) == 0) { replace = a + 10; no_run_empty = 1; continue; }
		if(strcmp(a, "--replace") == 0) { replace = "{}"; no_run_empty = 1; continue; }
		if(strncmp(a, "--max-chars=", 12) == 0) { max_chars = strtol(a + 12, NULL, 10); continue; }
		if(strcmp(a, "--max-chars") == 0) { if(++i >= argc) { fprintf(stderr, "%s: option requires an argument\n", prog); return 1; } max_chars = strtol(argv[i], NULL, 10); continue; }
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == '0') null_sep = 1;
				else if(c == 'r') no_run_empty = 1;
				else if(c == 't') verbose = 1;
				else if(c == 'd' || c == 'n' || c == 'L' || c == 'I' || c == 'i' || c == 's') {
					const char* val = NULL;
					if(c == 'i') {
						if(*p) { val = p; p += strlen(p); }
						else val = "{}";
						replace = val;
						no_run_empty = 1;
						continue;
					}
					if(*p) { val = p; p += strlen(p); }
					else {
						if(++i >= argc) { fprintf(stderr, "%s: option requires an argument -- '%c'\n", prog, c); return 1; }
						val = argv[i];
					}
					if(c == 'd') {
						have_delim = 1;
						delim = val[0];
						if(delim == '\\' && val[1] == 'n') delim = '\n';
						else if(delim == '\\' && val[1] == 't') delim = '\t';
						else if(delim == '\\' && val[1] == '0') delim = '\0';
					}
					else if(c == 'n') max_args = atoi(val);
					else if(c == 'L') max_lines = val[0] ? atoi(val) : 1;
					else if(c == 'I') { replace = val; no_run_empty = 1; }
					else if(c == 's') max_chars = strtol(val, NULL, 10);
				}
				else {
					fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c);
					usage(stderr);
					return 1;
				}
			}
			continue;
		}
		break;
	}

	int cmd_start = i;
	int ninit = argc - cmd_start;
	StrVec init;
	init.v = NULL; init.n = init.cap = 0;
	if(ninit <= 0) {
		sv_push(&init, ct_xstrdup("echo"));
	}
	else {
		for(i = cmd_start; i < argc; i++)
			sv_push(&init, ct_xstrdup(argv[i]));
	}

	ItemVec items;
	memset(&items, 0, sizeof(items));
	size_t inlen = 0;
	char* input = slurp_stdin(&inlen);
	if(null_sep)
		parse_nul_items(input, inlen, &items);
	else if(have_delim)
		parse_delim_items(input, inlen, delim, &items);
	else if(max_lines > 0 || replace != NULL)
		parse_lines_default(input, inlen, &items);
	else
		parse_quoted_tokens(input, inlen, &items);
	free(input);

	int final_status = 0;
	int any_run = 0;
	if(replace != NULL) {
		int idx;
		for(idx = 0; idx < items.n; idx++) {
			StrVec child;
			memset(&child, 0, sizeof(child));
			int found = 0;
			for(i = 0; i < init.n; i++) {
				char* r = replace_all(init.v[i], replace, items.v[idx].data);
				if(strstr(init.v[i], replace) != NULL) found = 1;
				sv_push(&child, r);
			}
			(void)found;
			sv_push(&child, NULL);
			int st = 0;
			int rc = run_command(child.v, verbose, &st);
			any_run = 1;
			if(rc == 127) final_status = 127;
			else if(rc > 0 && final_status == 0) final_status = 123;
			sv_free(&child);
		}
		if(!any_run && !no_run_empty) {
			StrVec child;
			memset(&child, 0, sizeof(child));
			for(i = 0; i < init.n; i++) sv_push(&child, ct_xstrdup(init.v[i]));
			sv_push(&child, NULL);
			int st = 0;
			int rc = run_command(child.v, verbose, &st);
			if(rc == 127) final_status = 127;
			else if(rc > 0) final_status = 123;
			sv_free(&child);
		}
	}
	else {
		int start = 0;
		long total = 0;
		int batch_items = 0;
		while(start < items.n) {
			int end = start;
			long blen = 0;
			int count = 0;
			for(i = 0; i < init.n; i++) blen += (long)strlen(init.v[i]) + 1;
			while(end < items.n) {
				if(max_args > 0 && count >= max_args) break;
				if(max_lines > 0 && count >= max_lines) break;
				long il = (long)items.v[end].len + 1;
				if(count > 0 && blen + il > max_chars) break;
				blen += il;
				count++;
				end++;
			}
			StrVec child;
			memset(&child, 0, sizeof(child));
			for(i = 0; i < init.n; i++) sv_push(&child, ct_xstrdup(init.v[i]));
			for(i = start; i < end; i++) sv_push(&child, ct_xstrdup(items.v[i].data));
			sv_push(&child, NULL);
			int st = 0;
			int rc = run_command(child.v, verbose, &st);
			any_run = 1;
			if(rc == 127) final_status = 127;
			else if(rc > 0 && final_status == 0) final_status = 123;
			sv_free(&child);
			start = end;
			(void)total; (void)batch_items;
		}
		if(items.n == 0 && !no_run_empty) {
			StrVec child;
			memset(&child, 0, sizeof(child));
			for(i = 0; i < init.n; i++) sv_push(&child, ct_xstrdup(init.v[i]));
			sv_push(&child, NULL);
			int st = 0;
			int rc = run_command(child.v, verbose, &st);
			if(rc == 127) final_status = 127;
			else if(rc > 0) final_status = 123;
			sv_free(&child);
		}
	}
	sv_free(&init);
	for(i = 0; i < items.n; i++) free(items.v[i].data);
	free(items.v);
	return final_status;
}
