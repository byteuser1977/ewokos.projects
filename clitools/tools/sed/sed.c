/* sed - stream editor (compact POSIX/GNU-compatible subset).
   Supports -n -e -f -E/-r -i, addresses (line, $, /re/, ranges, !),
   s/// (g p I N), d p q n N = a i c y h H g G x r w. */
#include <clitools.h>
#include <ctype.h>
#include <regex.h>

static const char* prog = "sed";

static void usage(FILE* out) {
	fprintf(out, "Usage: sed [OPTION]... {script-only-if-no-other-script} [input-file]...\n");
	fprintf(out, "  -n, --quiet, --silent     suppress automatic printing of pattern space\n");
	fprintf(out, "  -e script, --expression=script  add the script to the commands to be executed\n");
	fprintf(out, "  -f script-file, --file=script-file  add the contents of script-file\n");
	fprintf(out, "  -i[SUFFIX], --in-place[=SUFFIX]  edit files in place\n");
	fprintf(out, "  -E, -r, --regexp-extended use extended regular expressions\n");
	fprintf(out, "      --help                display this help and exit\n");
	fprintf(out, "      --version             output version information and exit\n");
}

enum { A_NONE = 0, A_LINE, A_LAST, A_RE };

typedef struct {
	int type;
	long line;
	char* pat;
	regex_t re;
	int has_re;
} Addr;

enum {
	C_P = 'p', C_D = 'd', C_Q = 'q', C_N = 'n', C_CAPN = 'N',
	C_H = 'h', C_CAPH = 'H', C_G = 'g', C_CAPG = 'G', C_X = 'x',
	C_EQ = '=', C_A = 'a', C_I = 'i', C_C = 'c', C_Y = 'y',
	C_S = 's', C_R = 'r', C_W = 'w', C_NOOP = ':'
};

typedef struct {
	Addr a1, a2;
	int has_range;
	int range_active;
	int negate;
	char op;
	char* text;      /* a/i/c text, y src/dst, r/w filename */
	char* text2;     /* y dst */
	char* sub_re;    /* s pattern */
	char* sub_rep;
	int sub_global;
	int sub_print;
	int sub_icase;
	int sub_nth;
	regex_t re;
	int has_re;
	int ere;
} Cmd;

static int g_quiet = 0;
static int g_ere = 0;
static int g_inplace = 0;
static const char* g_backup = NULL;
static Cmd* g_cmds = NULL;
static int g_ncmds = 0;
static char* g_last_re = NULL;

static Cmd* new_cmd(void) {
	g_cmds = (Cmd*)ct_xrealloc(g_cmds, (size_t)(g_ncmds + 1) * sizeof(Cmd));
	Cmd* c = &g_cmds[g_ncmds++];
	memset(c, 0, sizeof(*c));
	return c;
}

static char* trim_dup(const char* s) {
	while(*s == ' ' || *s == '\t') s++;
	size_t n = strlen(s);
	while(n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\n'))
		n--;
	return ct_xstrndup(s, n);
}

static char* read_delimited(const char** pp, char delim, int allow_escapes) {
	const char* p = *pp;
	CtBuf b;
	ct_buf_init(&b);
	while(*p && *p != delim) {
		if(*p == '\\' && p[1] != 0) {
			if(allow_escapes && p[1] == delim) { ct_buf_addc(&b, delim); p += 2; continue; }
			ct_buf_addc(&b, *p++);
			ct_buf_addc(&b, *p++);
			continue;
		}
		ct_buf_addc(&b, *p++);
	}
	if(*p == delim) p++;
	*pp = p;
	return b.data;
}

static char* normalize_regex(const char* pat) {
	CtBuf b;
	ct_buf_init(&b);
	const char* p = pat;
	while(*p) {
		if(*p == '\\' && p[1]) {
			char c = p[1];
			if(c == 'n') { ct_buf_addc(&b, '\n'); p += 2; continue; }
			if(c == 't') { ct_buf_addc(&b, '\t'); p += 2; continue; }
			if(c == 'r') { ct_buf_addc(&b, '\r'); p += 2; continue; }
			ct_buf_addc(&b, *p++);
			ct_buf_addc(&b, *p++);
			continue;
		}
		ct_buf_addc(&b, *p++);
	}
	return b.data;
}

static int compile_addr_re(Addr* a, const char* pat, int icase) {
	int flags = (g_ere ? REG_EXTENDED : 0) | (icase ? REG_ICASE : 0);
	if(a->has_re) { regfree(&a->re); a->has_re = 0; }
	char* norm = normalize_regex(pat);
	int rc = regcomp(&a->re, norm, flags);
	free(norm);
	if(rc != 0)
		return -1;
	a->has_re = 1;
	a->pat = ct_xstrdup(pat);
	return 0;
}

static int parse_addr(const char** pp, Addr* a, int in_range) {
	const char* p = *pp;
	memset(a, 0, sizeof(*a));
	while(*p == ' ' || *p == '\t') p++;
	if(*p == '$') { a->type = A_LAST; p++; *pp = p; return 0; }
	if(isdigit((unsigned char)*p)) {
		long n = 0;
		while(isdigit((unsigned char)*p)) { n = n * 10 + (*p - '0'); p++; }
		a->type = A_LINE;
		a->line = n;
		*pp = p;
		return 0;
	}
	if(*p == '/' || *p == '\\') {
		char delim = '/';
		if(*p == '\\') {
			p++;
			if(*p == 0) return -1;
			delim = *p++;
		}
		else p++;
		char* pat = read_delimited(&p, delim, 0);
		int icase = 0;
		if(*p == 'I' || *p == 'i') { icase = 1; p++; }
		(void)in_range;
		a->type = A_RE;
		if(pat[0] == 0 && g_last_re != NULL)
			free(pat), pat = ct_xstrdup(g_last_re);
		else {
			free(g_last_re);
			g_last_re = ct_xstrdup(pat);
		}
		if(compile_addr_re(a, pat, icase) != 0) {
			fprintf(stderr, "%s: invalid regular expression: %s\n", prog, pat);
			free(pat);
			return -1;
		}
		free(pat);
		*pp = p;
		return 0;
	}
	return 1; /* no address */
}

static int unescape_delim_str(const char* s, char** out) {
	CtBuf b;
	ct_buf_init(&b);
	const char* p = s;
	while(*p) {
		if(*p == '\\' && p[1]) {
			p++;
			if(*p == 'n') ct_buf_addc(&b, '\n');
			else if(*p == 't') ct_buf_addc(&b, '\t');
			else if(*p == 'r') ct_buf_addc(&b, '\r');
			else ct_buf_addc(&b, *p);
			p++;
		}
		else ct_buf_addc(&b, *p++);
	}
	*out = b.data;
	return 0;
}

static int parse_script(const char* script) {
	const char* p = script;
	while(*p) {
		while(*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == ';')) p++;
		if(*p == 0) break;
		if(*p == '#') {
			while(*p && *p != '\n') p++;
			continue;
		}
		Cmd* c = new_cmd();
		int r = parse_addr(&p, &c->a1, 0);
		if(r < 0) return -1;
		if(r == 0) {
			const char* save = p;
			while(*p == ' ' || *p == '\t') p++;
			if(*p == ',') {
				p++;
				if(parse_addr(&p, &c->a2, 1) != 0) {
					fprintf(stderr, "%s: missing address after comma\n", prog);
					return -1;
				}
				c->has_range = 1;
			}
			else p = save;
		}
		while(*p == ' ' || *p == '\t') p++;
		if(*p == '!') {
			c->negate = 1;
			p++;
			while(*p == ' ' || *p == '\t') p++;
		}
		if(*p == 0 || *p == '\n' || *p == ';') {
			if(*p == '\n' || *p == ';') p++;
			if(c->op == 0) { g_ncmds--; continue; }
		}
		char op = *p++;
		c->op = op;
		if(op == '{' || op == '}') {
			/* braces are accepted but flattened: inner commands carry no outer
			   address in this compact implementation */
			continue;
		}
		if(op == 'p' || op == 'd' || op == 'q' || op == 'Q' || op == 'n' || op == 'N' ||
				op == 'h' || op == 'H' || op == 'g' || op == 'G' || op == 'x' || op == '=' ||
				op == 'l' || op == 'D' || op == 'P') {
			if(op == 'q' || op == 'Q') {
				/* optional exit status digits */
				while(isdigit((unsigned char)*p)) p++;
			}
			continue;
		}
		if(op == 'a' || op == 'i' || op == 'c') {
			if(*p == '\\') p++;
			const char* start = p;
			while(*p && *p != '\n') p++;
			c->text = trim_dup(start);
			if(*p == '\n') p++;
			continue;
		}
		if(op == 'y') {
			if(*p == 0) { fprintf(stderr, "%s: unterminated `y'\n", prog); return -1; }
			char delim = *p++;
			char* a = read_delimited(&p, delim, 1);
			char* b = read_delimited(&p, delim, 1);
			char* ua = NULL, *ub = NULL;
			unescape_delim_str(a, &ua);
			unescape_delim_str(b, &ub);
			free(a); free(b);
			if(strlen(ua) != strlen(ub)) {
				fprintf(stderr, "%s: strings for y command have different lengths\n", prog);
				free(ua); free(ub);
				return -1;
			}
			c->text = ua;
			c->text2 = ub;
			continue;
		}
		if(op == 's') {
			if(*p == 0) { fprintf(stderr, "%s: unterminated `s'\n", prog); return -1; }
			char delim = *p++;
			char* re = read_delimited(&p, delim, 0);
			char* rep = read_delimited(&p, delim, 0);
			c->sub_re = re;
			c->sub_rep = rep;
			while(*p && *p != ';' && *p != '\n' && *p != ' ' && *p != '\t') {
				char f = *p++;
				if(f == 'g') c->sub_global = 1;
				else if(f == 'p') c->sub_print = 1;
				else if(f == 'I' || f == 'i') c->sub_icase = 1;
				else if(isdigit((unsigned char)f)) {
					int n = f - '0';
					while(isdigit((unsigned char)*p)) n = n * 10 + (*p++ - '0');
					c->sub_nth = n;
				}
				else {
					fprintf(stderr, "%s: unknown option to `s'\n", prog);
					return -1;
				}
			}
			if(c->sub_re[0] == 0 && g_last_re != NULL) {
				free(c->sub_re);
				c->sub_re = ct_xstrdup(g_last_re);
			}
			else {
				free(g_last_re);
				g_last_re = ct_xstrdup(c->sub_re);
			}
			int flags = (g_ere ? REG_EXTENDED : 0) | (c->sub_icase ? REG_ICASE : 0);
			char* norm = normalize_regex(c->sub_re);
			int rc = regcomp(&c->re, norm, flags);
			free(norm);
			if(rc != 0) {
				fprintf(stderr, "%s: invalid regular expression: %s\n", prog, c->sub_re);
				return -1;
			}
			c->has_re = 1;
			continue;
		}
		if(op == 'r' || op == 'w') {
			const char* start = p;
			while(*p && *p != '\n') p++;
			c->text = trim_dup(start);
			if(*p == '\n') p++;
			continue;
		}
		if(op == ':' || op == 'b' || op == 't') {
			while(*p && *p != '\n' && *p != ';') p++;
			if(*p == '\n' || *p == ';') p++;
			c->op = C_NOOP;
			continue;
		}
		fprintf(stderr, "%s: unknown command: `%c'\n", prog, op);
		return -1;
	}
	return 0;
}

static int addr_matches(const Addr* a, const char* line, long lineno, int is_last) {
	if(a->type == A_NONE) return 1;
	if(a->type == A_LINE) return a->line == lineno;
	if(a->type == A_LAST) return is_last;
	if(a->type == A_RE) return regexec(&a->re, line, 0, NULL, 0) == 0;
	return 0;
}

static char* substitute(const Cmd* c, const char* pat, int* changed) {
	const char* p = pat;
	CtBuf out;
	ct_buf_init(&out);
	int count = 0;
	int replaced = 0;
	while(*p || count == 0) {
		regmatch_t pm[10];
		if(regexec(&c->re, p, 10, pm, 0) != 0) {
			ct_buf_add(&out, p);
			break;
		}
		/* copy prefix */
		if(pm[0].rm_so > 0)
			ct_buf_addn(&out, p, (size_t)pm[0].rm_so);
		count++;
		int do_rep = 1;
		if(c->sub_nth > 0 && count != c->sub_nth) do_rep = 0;
		if(c->sub_nth > 0 && count > c->sub_nth) { do_rep = 0; }
		if(c->sub_nth == 0 || count <= c->sub_nth) {
			if(do_rep) {
				/* expand replacement */
				const char* r = c->sub_rep;
				while(*r) {
					if(*r == '&') {
						ct_buf_addn(&out, p + pm[0].rm_so, (size_t)(pm[0].rm_eo - pm[0].rm_so));
						r++;
					}
					else if(*r == '\\' && r[1]) {
						r++;
						if(*r >= '0' && *r <= '9') {
							int g = *r - '0';
							if(g < 10 && pm[g].rm_so >= 0)
								ct_buf_addn(&out, p + pm[g].rm_so, (size_t)(pm[g].rm_eo - pm[g].rm_so));
						}
						else if(*r == 'n') ct_buf_addc(&out, '\n');
						else if(*r == 't') ct_buf_addc(&out, '\t');
						else if(*r == 'r') ct_buf_addc(&out, '\r');
						else ct_buf_addc(&out, *r);
						r++;
					}
					else ct_buf_addc(&out, *r++);
				}
				replaced = 1;
				if(c->sub_nth > 0 && count >= c->sub_nth) {
					const char* rest = p + pm[0].rm_eo;
					ct_buf_add(&out, rest);
					break;
				}
			}
			else {
				ct_buf_addn(&out, p + pm[0].rm_so, (size_t)(pm[0].rm_eo - pm[0].rm_so));
			}
		}
		size_t advance = (size_t)pm[0].rm_eo;
		if(!c->sub_global && c->sub_nth == 0) {
			ct_buf_add(&out, p + advance);
			break;
		}
		if(advance == 0) {
			if(p[0]) { ct_buf_addc(&out, p[0]); advance = 1; }
			else break;
		}
		p += advance;
		if(*p == 0 && c->sub_global) break;
		if(c->sub_nth > 0 && count >= c->sub_nth) {
			ct_buf_add(&out, p);
			break;
		}
		if(*p == 0) break;
	}
	if(replaced) *changed = 1;
	return out.data;
}

static void print_line(FILE* out, const char* s) {
	fputs(s, out);
	fputc('\n', out);
}

/* Process one input stream (array of lines). */
static int process_lines(char** lines, int n, FILE* out) {
	char* hold = ct_xstrdup("");
	int i;
	for(i = 0; i < n; i++) {
		int last = (i == n - 1);
		long lineno = (long)i + 1;
		char* pat = ct_xstrdup(lines[i]);
		int deleted = 0;
		int quit_after = 0;
		int exit_code = 0;
		char** queue = NULL;
		int nqueue = 0;
		int cmd_i;
		for(cmd_i = 0; cmd_i < g_ncmds; cmd_i++) {
			Cmd* c = &g_cmds[cmd_i];
			int matched = 0;
			if(c->has_range) {
				if(!c->range_active) {
					if(addr_matches(&c->a1, pat, lineno, last)) {
						c->range_active = 1;
						matched = 1;
						if(c->a2.type == A_LINE && c->a2.line == lineno)
							c->range_active = 0;
					}
				}
				else {
					matched = 1;
					if(addr_matches(&c->a2, pat, lineno, last))
						c->range_active = 0;
				}
			}
			else {
				matched = addr_matches(&c->a1, pat, lineno, last);
			}
			if(c->negate) matched = !matched;
			if(!matched) continue;
			char op = c->op;
			if(op == C_P) {
				print_line(out, pat);
			}
			else if(op == C_D) {
				deleted = 1;
				break;
			}
			else if(op == C_Q) {
				quit_after = 1;
				break;
			}
			else if(op == C_EQ) {
				fprintf(out, "%ld\n", lineno);
			}
			else if(op == C_H) {
				free(hold);
				hold = ct_xstrdup(pat);
			}
			else if(op == C_CAPH) {
				CtBuf b; ct_buf_init(&b);
				ct_buf_add(&b, hold); ct_buf_addc(&b, '\n'); ct_buf_add(&b, pat);
				free(hold); hold = b.data;
			}
			else if(op == C_G) {
				free(pat); pat = ct_xstrdup(hold);
			}
			else if(op == C_CAPG) {
				CtBuf b; ct_buf_init(&b);
				ct_buf_add(&b, pat); ct_buf_addc(&b, '\n'); ct_buf_add(&b, hold);
				free(pat); pat = b.data;
			}
			else if(op == C_X) {
				char* t = pat; pat = ct_xstrdup(hold); free(hold); hold = t;
			}
			else if(op == C_N) {
				/* n: print pattern (unless -n), then read next line into pattern */
				if(!g_quiet) print_line(out, pat);
				if(i + 1 < n) {
					i++;
					free(pat);
					pat = ct_xstrdup(lines[i]);
					last = (i == n - 1);
					lineno = (long)i + 1;
				}
				else {
					deleted = 1;
					break;
				}
			}
			else if(op == C_CAPN) {
				/* N: append next input line to pattern space */
				if(i + 1 < n) {
					CtBuf b; ct_buf_init(&b);
					ct_buf_add(&b, pat); ct_buf_addc(&b, '\n'); ct_buf_add(&b, lines[++i]);
					free(pat); pat = b.data;
					last = (i == n - 1);
					lineno = (long)i + 1;
				}
				else {
					if(!g_quiet) print_line(out, pat);
					deleted = 1;
					break;
				}
			}
			else if(op == C_A) {
				queue = (char**)ct_xrealloc(queue, (size_t)(nqueue + 1) * sizeof(char*));
				queue[nqueue++] = ct_xstrdup(c->text);
			}
			else if(op == C_I) {
				print_line(out, c->text);
			}
			else if(op == C_C) {
				print_line(out, c->text);
				deleted = 1;
				break;
			}
			else if(op == C_Y) {
				size_t k;
				for(k = 0; pat[k]; k++) {
					char* q = strchr(c->text, pat[k]);
					if(q != NULL) pat[k] = c->text2[q - c->text];
				}
			}
			else if(op == C_S) {
				int ch = 0;
				char* npat = substitute(c, pat, &ch);
				if(ch) {
					free(pat);
					pat = npat;
					if(c->sub_print) print_line(out, pat);
				}
				else free(npat);
			}
			else if(op == C_R) {
				FILE* rf = fopen(c->text, "r");
				if(rf != NULL) {
					char* rl; size_t rl_len;
					while((rl = ct_readline(rf, &rl_len)) != NULL) {
						ct_chomp(rl, &rl_len);
						queue = (char**)ct_xrealloc(queue, (size_t)(nqueue + 1) * sizeof(char*));
						queue[nqueue++] = rl;
					}
					fclose(rf);
				}
			}
			else if(op == C_W) {
				FILE* wf = fopen(c->text, "a");
				if(wf != NULL) { fprintf(wf, "%s\n", pat); fclose(wf); }
			}
		}
		if(!deleted && !g_quiet)
			print_line(out, pat);
		int q;
		for(q = 0; q < nqueue; q++) { print_line(out, queue[q]); free(queue[q]); }
		free(queue);
		free(pat);
		if(quit_after) { free(hold); return exit_code ? exit_code : -1; }
	}
	free(hold);
	return 0;
}

static int copy_file_to(const char* src, const char* dst) {
	FILE* in = fopen(src, "rb");
	if(in == NULL) return -1;
	FILE* out = fopen(dst, "wb");
	if(out == NULL) { fclose(in); return -1; }
	char buf[8192];
	size_t n;
	while((n = fread(buf, 1, sizeof(buf), in)) > 0) {
		if(fwrite(buf, 1, n, out) != n) { fclose(in); fclose(out); return -1; }
	}
	int err = ferror(in);
	fclose(in);
	if(fclose(out) != 0) err = 1;
	return err ? -1 : 0;
}

int main(int argc, char** argv) {
	char* script = NULL;
	size_t script_len = 0;
	int have_script = 0;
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
		if(strcmp(a, "--version") == 0) { printf("sed (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--quiet") == 0 || strcmp(a, "--silent") == 0) { g_quiet = 1; continue; }
		if(strcmp(a, "--regexp-extended") == 0) { g_ere = 1; continue; }
		if(strncmp(a, "--expression=", 13) == 0) {
			const char* val = a + 13;
			size_t vl = strlen(val);
			if(have_script) {
				script = (char*)ct_xrealloc(script, script_len + 1 + vl + 1);
				script[script_len++] = '\n';
				memcpy(script + script_len, val, vl + 1);
				script_len += vl;
			}
			else {
				script = ct_xstrdup(val);
				script_len = vl;
				have_script = 1;
			}
			continue;
		}
		if(strncmp(a, "--file=", 7) == 0) {
			FILE* fp = fopen(a + 7, "r");
			if(fp == NULL) { fprintf(stderr, "%s: %s: %s\n", prog, a + 7, strerror(errno)); return 2; }
			char* buff; size_t bl;
			while((buff = ct_readline(fp, &bl)) != NULL) {
				if(have_script) {
					script = (char*)ct_xrealloc(script, script_len + bl + 1);
					memcpy(script + script_len, buff, bl);
					script_len += bl;
					script[script_len] = 0;
				}
				else {
					script = ct_xstrdup(buff);
					script_len = bl;
					have_script = 1;
				}
				free(buff);
			}
			fclose(fp);
			continue;
		}
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == 'n') g_quiet = 1;
				else if(c == 'E' || c == 'r') g_ere = 1;
				else if(c == 'i') {
					g_inplace = 1;
					if(*p) { g_backup = p; p += strlen(p); }
				}
				else if(c == 'e' || c == 'f') {
					const char* val;
					if(*p) { val = p; p += strlen(p); }
					else {
						if(++i >= argc) { fprintf(stderr, "%s: option requires an argument -- '%c'\n", prog, c); return 2; }
						val = argv[i];
					}
					char* text = NULL;
					size_t tl = 0;
					if(c == 'e') { text = ct_xstrdup(val); tl = strlen(val); }
					else {
						FILE* fp = fopen(val, "r");
						if(fp == NULL) { fprintf(stderr, "%s: %s: %s\n", prog, val, strerror(errno)); return 2; }
						char* buff; size_t bl;
						CtBuf b; ct_buf_init(&b);
						while((buff = ct_readline(fp, &bl)) != NULL) { ct_buf_addn(&b, buff, bl); free(buff); }
						fclose(fp);
						text = b.data; tl = b.len;
					}
					if(have_script) {
						script = (char*)ct_xrealloc(script, script_len + 1 + tl + 1);
						script[script_len++] = '\n';
						memcpy(script + script_len, text, tl + 1);
						script_len += tl;
					}
					else {
						script = text; script_len = tl; have_script = 1; text = NULL;
					}
					free(text);
				}
				else if(c == 's') { /* -s: separate streams; ignore */ }
				else {
					fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c);
					usage(stderr);
					return 2;
				}
			}
			continue;
		}
		if(!have_script) {
			script = ct_xstrdup(a);
			script_len = strlen(a);
			have_script = 1;
		}
		else files[nfiles++] = a;
	}
	if(!have_script) { usage(stderr); return 2; }
	if(parse_script(script) != 0) { free(script); return 2; }

	int status = 0;
	if(nfiles == 0) {
		char** lines = NULL;
		int n = 0, cap = 0;
		char* raw; size_t len;
		while((raw = ct_readline(stdin, &len)) != NULL) {
			ct_chomp(raw, &len);
			if(n == cap) { cap = cap == 0 ? 256 : cap * 2; lines = (char**)ct_xrealloc(lines, (size_t)cap * sizeof(char*)); }
			lines[n++] = raw;
		}
		int r = process_lines(lines, n, stdout);
		if(r > 0) return r;
		for(i = 0; i < n; i++) free(lines[i]);
		free(lines);
	}
	else {
		for(i = 0; i < nfiles; i++) {
			FILE* fp = fopen(files[i], "r");
			if(fp == NULL) {
				fprintf(stderr, "%s: can't read %s: %s\n", prog, files[i], strerror(errno));
				status = 2;
				continue;
			}
			char** lines = NULL;
			int n = 0, cap = 0;
			char* raw; size_t len;
			while((raw = ct_readline(fp, &len)) != NULL) {
				ct_chomp(raw, &len);
				if(n == cap) { cap = cap == 0 ? 256 : cap * 2; lines = (char**)ct_xrealloc(lines, (size_t)cap * sizeof(char*)); }
				lines[n++] = raw;
			}
			fclose(fp);
			if(g_inplace) {
				CtBuf out; ct_buf_init(&out);
				for(int k = 0; k < g_ncmds; k++) g_cmds[k].range_active = 0;
				FILE* tf = tmpfile();
				if(tf == NULL) {
					fprintf(stderr, "%s: tmpfile: %s\n", prog, strerror(errno));
					status = 2;
				}
				else {
					process_lines(lines, n, tf);
					fflush(tf);
					rewind(tf);
					char buf[4096]; size_t nr;
					while((nr = fread(buf, 1, sizeof(buf), tf)) > 0)
						ct_buf_addn(&out, buf, nr);
					fclose(tf);
					if(g_backup != NULL) {
						CtBuf bk; ct_buf_init(&bk);
						ct_buf_add(&bk, files[i]);
						ct_buf_add(&bk, g_backup);
						if(copy_file_to(files[i], bk.data) != 0) {
							fprintf(stderr, "%s: cannot create backup file '%s': %s\n", prog, bk.data, strerror(errno));
							status = 2;
						}
						ct_buf_free(&bk);
					}
					FILE* wf = fopen(files[i], "w");
					if(wf == NULL) {
						fprintf(stderr, "%s: %s: %s\n", prog, files[i], strerror(errno));
						status = 2;
					}
					else {
						fwrite(out.data, 1, out.len, wf);
						fclose(wf);
					}
					ct_buf_free(&out);
				}
			}
			else {
				for(int k = 0; k < g_ncmds; k++) g_cmds[k].range_active = 0;
				process_lines(lines, n, stdout);
			}
			for(int k = 0; k < n; k++) free(lines[k]);
			free(lines);
		}
	}
	free(script);
	free(files);
	return status;
}
