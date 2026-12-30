/* expr - evaluate expressions (POSIX expr integer/string expression evaluator). */
#include <clitools.h>
#include <ctype.h>
#include <regex.h>
#include <limits.h>

static const char* prog = "expr";

static void usage(FILE* out) {
	fprintf(out, "Usage: expr EXPRESSION\n");
	fprintf(out, "Evaluate EXPRESSION and print its value.\n");
	fprintf(out, "  --help     display this help and exit\n");
	fprintf(out, "  --version  output version information and exit\n");
}

typedef struct {
	int is_int;
	long long i;
	char* s;
} Val;

static int err_status = 0;

static void val_init_str(Val* v, const char* s) {
	v->is_int = 0;
	v->i = 0;
	v->s = ct_xstrdup(s ? s : "");
}

static void val_init_int(Val* v, long long i) {
	v->is_int = 1;
	v->i = i;
	v->s = NULL;
}

static void val_free(Val* v) {
	free(v->s);
	v->s = NULL;
}

static const char* val_str(Val* v) {
	if(v->is_int) {
		char buf[32];
		snprintf(buf, sizeof(buf), "%lld", v->i);
		free(v->s);
		v->s = ct_xstrdup(buf);
		v->is_int = 1;
		return v->s;
	}
	return v->s ? v->s : "";
}

static int val_truth(const Val* v) {
	if(v->is_int) return v->i != 0;
	return v->s != NULL && v->s[0] != 0;
}

static int str_is_int(const char* s, long long* out) {
	if(s == NULL || *s == 0) return 0;
	const char* p = s;
	if(*p == '-' || *p == '+') p++;
	if(!isdigit((unsigned char)*p)) return 0;
	while(*p) {
		if(!isdigit((unsigned char)*p)) return 0;
		p++;
	}
	char* endp;
	errno = 0;
	long long v = strtoll(s, &endp, 10);
	if(errno == ERANGE) return 0;
	if(out) *out = v;
	return 1;
}

static int val_to_int(Val* v, long long* out) {
	if(v->is_int) { *out = v->i; return 1; }
	if(str_is_int(v->s, out)) return 1;
	fprintf(stderr, "%s: non-integer argument\n", prog);
	err_status = 2;
	return 0;
}

static int tok_idx = 0;
static int tok_argc = 0;
static char** tok_argv = NULL;
static int syntax_error = 0;

static const char* peek(void) {
	return tok_idx < tok_argc ? tok_argv[tok_idx] : NULL;
}

static const char* next(void) {
	if(tok_idx >= tok_argc) return NULL;
	return tok_argv[tok_idx++];
}

static int is_op(const char* t, const char* op) {
	return t != NULL && strcmp(t, op) == 0;
}

static int is_keyword(const char* t, const char* kw) {
	if(t == NULL) return 0;
	if(t[0] == '\\' && t[1] == kw[0] && strcmp(t + 1, kw) == 0) return 1;
	return strcmp(t, kw) == 0;
}

static int parse_or(Val* out);

static void syntax_err(void) {
	if(!syntax_error) {
		fprintf(stderr, "%s: syntax error\n", prog);
		syntax_error = 1;
		err_status = 2;
	}
}

static int parse_primary(Val* out) {
	const char* t = peek();
	if(t == NULL) { syntax_err(); val_init_str(out, ""); return 0; }
	if(strcmp(t, "(") == 0 || strcmp(t, "\\(") == 0) {
		next();
		parse_or(out);
		const char* c = next();
		if(c == NULL || !(strcmp(c, ")") == 0 || strcmp(c, "\\)") == 0))
			syntax_err();
		return 1;
	}
	if(is_keyword(t, "length")) {
		next();
		Val a;
		if(!parse_primary(&a)) return 0;
		const char* s = val_str(&a);
		long long len = (long long)strlen(s);
		val_free(&a);
		val_init_int(out, len);
		return 1;
	}
	if(is_keyword(t, "index")) {
		next();
		Val a, b;
		if(!parse_primary(&a)) return 0;
		if(!parse_primary(&b)) { val_free(&a); return 0; }
		const char* s = val_str(&a);
		const char* chars = val_str(&b);
		char* pos = NULL;
		const char* p;
		for(p = chars; *p; p++) {
			pos = strchr(s, *p);
			if(pos != NULL) break;
		}
		long long idx = pos != NULL ? (long long)(pos - s) + 1 : 0;
		val_free(&a); val_free(&b);
		val_init_int(out, idx);
		return 1;
	}
	if(is_keyword(t, "substr")) {
		next();
		Val a, b, c;
		if(!parse_primary(&a)) return 0;
		if(!parse_primary(&b)) { val_free(&a); return 0; }
		if(!parse_primary(&c)) { val_free(&a); val_free(&b); return 0; }
		const char* s = val_str(&a);
		long long pos, len;
		if(!val_to_int(&b, &pos) || !val_to_int(&c, &len)) { val_free(&a); val_free(&b); val_free(&c); val_init_str(out, ""); return 0; }
		size_t slen = strlen(s);
		if(pos < 1) pos = 1;
		if(len < 0) len = 0;
		size_t start = (size_t)(pos - 1);
		if(start > slen) start = slen;
		size_t l = (size_t)len;
		if(start + l > slen) l = slen - start;
		char* res = ct_xstrndup(s + start, l);
		val_free(&a); val_free(&b); val_free(&c);
		out->is_int = 0; out->i = 0; out->s = res;
		return 1;
	}
	if(is_keyword(t, "match") || is_keyword(t, ":")) {
		next();
		Val a, b;
		if(!parse_primary(&a)) return 0;
		const char* pat = peek();
		if(pat == NULL) { val_free(&a); syntax_err(); val_init_int(out, 0); return 0; }
		if(!parse_primary(&b)) { val_free(&a); return 0; }
		const char* s = val_str(&a);
		const char* restr = val_str(&b);
		regex_t re;
		long long result = 0;
		if(regcomp(&re, restr, 0) == 0) {
			regmatch_t pm[2];
			if(regexec(&re, s, 2, pm, 0) == 0) {
				if(re.re_nsub >= 1 && pm[1].rm_so >= 0)
					result = (long long)(pm[1].rm_eo - pm[1].rm_so);
				else
					result = (long long)(pm[0].rm_eo - pm[0].rm_so);
			}
			regfree(&re);
		}
		else {
			fprintf(stderr, "%s: invalid regular expression\n", prog);
			err_status = 2;
		}
		val_free(&a); val_free(&b);
		val_init_int(out, result);
		return 1;
	}
	next();
	if(strcmp(t, "0") == 0) { val_init_int(out, 0); return 1; }
	{
		long long iv;
		if(str_is_int(t, &iv)) { val_init_int(out, iv); return 1; }
	}
	val_init_str(out, t);
	return 1;
}

static int parse_unary(Val* out) {
	const char* t = peek();
	if(is_op(t, "-")) {
		next();
		Val a;
		if(!parse_primary(&a)) { val_init_int(out, 0); return 0; }
		long long i;
		if(!val_to_int(&a, &i)) { val_free(&a); val_init_int(out, 0); return 0; }
		val_free(&a);
		val_init_int(out, -i);
		return 1;
	}
	return parse_primary(out);
}

static int parse_mul(Val* out) {
	if(!parse_unary(out)) return 0;
	for(;;) {
		const char* t = peek();
		if(!(is_op(t, "*") || is_op(t, "/") || is_op(t, "%"))) break;
		next();
		Val rhs;
		if(!parse_unary(&rhs)) { val_free(out); return 0; }
		long long a, b;
		if(!val_to_int(out, &a) || !val_to_int(&rhs, &b)) { val_free(out); val_free(&rhs); val_init_int(out, 0); return 0; }
		val_free(out); val_free(&rhs);
		long long r = 0;
		if(is_op(t, "*")) r = a * b;
		else if(is_op(t, "/")) {
			if(b == 0) { fprintf(stderr, "%s: division by zero\n", prog); err_status = 2; }
			else r = a / b;
		}
		else {
			if(b == 0) { fprintf(stderr, "%s: division by zero\n", prog); err_status = 2; }
			else r = a % b;
		}
		val_init_int(out, r);
	}
	return 1;
}

static int parse_add(Val* out) {
	if(!parse_mul(out)) return 0;
	for(;;) {
		const char* t = peek();
		if(!(is_op(t, "+") || is_op(t, "-"))) break;
		next();
		Val rhs;
		if(!parse_mul(&rhs)) { val_free(out); return 0; }
		long long a, b;
		if(!val_to_int(out, &a) || !val_to_int(&rhs, &b)) { val_free(out); val_free(&rhs); val_init_int(out, 0); return 0; }
		val_free(out); val_free(&rhs);
		val_init_int(out, is_op(t, "+") ? a + b : a - b);
	}
	return 1;
}

static int parse_match_operand(Val* out) {
	if(!parse_add(out)) return 0;
	for(;;) {
		const char* t = peek();
		if(!is_op(t, ":")) break;
		next();
		Val rhs;
		if(!parse_add(&rhs)) { val_free(out); return 0; }
		const char* s = val_str(out);
		const char* restr = val_str(&rhs);
		regex_t re;
		long long result = 0;
		if(regcomp(&re, restr, 0) == 0) {
			regmatch_t pm[2];
			if(regexec(&re, s, 2, pm, 0) == 0) {
				if(re.re_nsub >= 1 && pm[1].rm_so >= 0)
					result = (long long)(pm[1].rm_eo - pm[1].rm_so);
				else
					result = (long long)(pm[0].rm_eo - pm[0].rm_so);
			}
			regfree(&re);
		}
		else {
			fprintf(stderr, "%s: invalid regular expression\n", prog);
			err_status = 2;
		}
		val_free(out); val_free(&rhs);
		val_init_int(out, result);
	}
	return 1;
}

static int parse_cmp(Val* out) {
	if(!parse_match_operand(out)) return 0;
	for(;;) {
		const char* t = peek();
		if(!(is_op(t, "<") || is_op(t, "<=") || is_op(t, "=") || is_op(t, "==") ||
				is_op(t, "!=") || is_op(t, ">=") || is_op(t, ">"))) break;
		next();
		Val rhs;
		if(!parse_add(&rhs)) { val_free(out); return 0; }
		long long ai, bi;
		int cmp;
		if(out->is_int && rhs.is_int) {
			ai = out->i; bi = rhs.i;
			cmp = (ai < bi) ? -1 : (ai > bi ? 1 : 0);
		}
		else if(str_is_int(val_str(out), &ai) && str_is_int(val_str(&rhs), &bi)) {
			cmp = (ai < bi) ? -1 : (ai > bi ? 1 : 0);
		}
		else {
			cmp = strcmp(val_str(out), val_str(&rhs));
			if(cmp < 0) cmp = -1; else if(cmp > 0) cmp = 1;
		}
		int r = 0;
		if(is_op(t, "<")) r = cmp < 0;
		else if(is_op(t, "<=")) r = cmp <= 0;
		else if(is_op(t, "=") || is_op(t, "==")) r = cmp == 0;
		else if(is_op(t, "!=")) r = cmp != 0;
		else if(is_op(t, ">=")) r = cmp >= 0;
		else r = cmp > 0;
		val_free(out); val_free(&rhs);
		val_init_int(out, r);
	}
	return 1;
}

static int parse_and(Val* out) {
	if(!parse_cmp(out)) return 0;
	for(;;) {
		const char* t = peek();
		if(!is_op(t, "&")) break;
		next();
		Val rhs;
		if(!parse_cmp(&rhs)) { val_free(out); return 0; }
		int a = val_truth(out), b = val_truth(&rhs);
		if(a && b) { val_free(&rhs); /* result is left */ }
		else { val_free(out); val_free(&rhs); val_init_int(out, 0); }
	}
	return 1;
}

static int parse_or(Val* out) {
	if(!parse_and(out)) return 0;
	for(;;) {
		const char* t = peek();
		if(!is_op(t, "|")) break;
		next();
		Val rhs;
		if(!parse_and(&rhs)) { val_free(out); return 0; }
		if(val_truth(out)) { val_free(&rhs); }
		else { val_free(out); *out = rhs; }
	}
	return 1;
}

int main(int argc, char** argv) {
	int i;
	if(argc >= 2 && strcmp(argv[1], "--help") == 0) { usage(stdout); return 0; }
	if(argc >= 2 && strcmp(argv[1], "--version") == 0) { printf("expr (EwokOS clitools) 1.0\n"); return 0; }
	if(argc >= 2 && strcmp(argv[1], "--") == 0) i = 2; else i = 1;
	if(i >= argc) { usage(stderr); return 2; }
	tok_argv = argv;
	tok_argc = argc;
	tok_idx = i;
	Val out;
	parse_or(&out);
	if(!syntax_error && tok_idx < tok_argc) {
		fprintf(stderr, "%s: syntax error\n", prog);
		err_status = 2;
	}
	if(syntax_error) err_status = 2;
	if(err_status == 0) {
		const char* s = val_str(&out);
		printf("%s\n", s);
		if(out.is_int)
			return out.i == 0 ? 1 : 0;
		return out.s && out.s[0] ? 0 : 1;
	}
	val_free(&out);
	return 2;
}
