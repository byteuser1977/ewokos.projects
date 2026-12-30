/* printf - format and print data (POSIX/GNU printf utility). */
#include <clitools.h>
#include <ctype.h>
#include <stdarg.h>
#include <limits.h>

static const char* prog = "printf";

static void usage(FILE* out) {
	fprintf(out, "Usage: printf FORMAT [ARGUMENT]...\n");
	fprintf(out, "Print ARGUMENT(s) according to FORMAT.\n");
	fprintf(out, "  --help     display this help and exit\n");
	fprintf(out, "  --version  output version information and exit\n");
}

static int status = 0;
static int stop_output = 0;

static void emit_char(int c) {
	if(!stop_output && fputc(c, stdout) == EOF)
		status = 1;
}

/* Interpret backslash escapes from *pp (p points just after '\\'). Return
   decoded byte or -1 if no more output (-c), or -2 for a NUL byte. */
static int decode_escape(const char** pp) {
	const char* p = *pp;
	int c;
	if(*p == 0) { *pp = p; return '\\'; }
	if(*p >= '0' && *p <= '7') {
		int v = 0, n = 0;
		while(n < 3 && *p >= '0' && *p <= '7') { v = v * 8 + (*p - '0'); p++; n++; }
		*pp = p;
		return v & 0xff;
	}
	if(*p == 'x') {
		p++;
		int v = 0, n = 0;
		while(n < 2 && isxdigit((unsigned char)*p)) {
			int d = isdigit((unsigned char)*p) ? *p - '0' :
				(tolower((unsigned char)*p) - 'a' + 10);
			v = v * 16 + d; p++; n++;
		}
		*pp = p;
		return n > 0 ? (v & 0xff) : 'x';
	}
	if(*p == 'u' || *p == 'U') {
		int maxd = (*p == 'u') ? 4 : 8;
		p++;
		unsigned long v = 0;
		int n = 0;
		while(n < maxd && isxdigit((unsigned char)*p)) {
			int d = isdigit((unsigned char)*p) ? *p - '0' :
				(tolower((unsigned char)*p) - 'a' + 10);
			v = v * 16 + (unsigned)d; p++; n++;
		}
		*pp = p;
		if(n == 0) return (*p == 0) ? '\\' : -1;
		/* encode UTF-8 */
		if(v <= 0x7f) return (int)v;
		/* clamp to Unicode max */
		if(v > 0x10ffff) v = 0xfffd;
		if(v < 0x800) {
			/* two bytes: return first and stash second in static? keep simple: emit via caller? */
			static unsigned char extra[4];
			static int extra_len = 0, extra_pos = 0;
			extra_len = 0; extra_pos = 0;
			extra[extra_len++] = (unsigned char)(0xC0 | (v >> 6));
			extra[extra_len++] = (unsigned char)(0x80 | (v & 0x3f));
			(void)extra_pos;
			/* To emit multiple bytes, store remaining in a queue read by caller:
			   this helper cannot emit; so return first and caller handles? */
			/* For simplicity, printf utility outputs raw UTF-8 via queue; use static queue below */
			/* We'll just encode using a static queue implemented externally? Keep code simple: */
			/* fallback: write directly */
			if(!stop_output) {
				fputc(extra[0], stdout);
				fputc(extra[1], stdout);
			}
			return -3;
		}
		/* 3 or 4 bytes */
		int len = v < 0x10000 ? 3 : 4;
		unsigned char b[4];
		if(len == 3) {
			b[0] = (unsigned char)(0xE0 | (v >> 12));
			b[1] = (unsigned char)(0x80 | ((v >> 6) & 0x3f));
			b[2] = (unsigned char)(0x80 | (v & 0x3f));
		}
		else {
			b[0] = (unsigned char)(0xF0 | (v >> 18));
			b[1] = (unsigned char)(0x80 | ((v >> 12) & 0x3f));
			b[2] = (unsigned char)(0x80 | ((v >> 6) & 0x3f));
			b[3] = (unsigned char)(0x80 | (v & 0x3f));
		}
		if(!stop_output) fwrite(b, 1, (size_t)len, stdout);
		return -3;
	}
	switch(*p) {
		case 'a': c = '\a'; break;
		case 'b': c = '\b'; break;
		case 'f': c = '\f'; break;
		case 'n': c = '\n'; break;
		case 'r': c = '\r'; break;
		case 't': c = '\t'; break;
		case 'v': c = '\v'; break;
		case '\\': c = '\\'; break;
		case '"': c = '"'; break;
		case '\'': c = '\''; break;
		case 'c': stop_output = 1; *pp = p + 1; return -1;
		case 0: c = '\\'; p--; break;
		default: c = (unsigned char)*p; break;
	}
	*pp = p + 1;
	return c;
}

static int parse_int_arg(const char* s, long long* out) {
	if(s == NULL) { *out = 0; return 1; }
	while(*s == ' ' || *s == '\t') s++;
	if(s[0] == '\'' || s[0] == '"') {
		if(s[1]) { *out = (unsigned char)s[1]; return 1; }
		*out = 0; return 1;
	}
	char* endp = NULL;
	errno = 0;
	long long v = strtoll(s, &endp, 0);
	if(endp == s || (endp && *endp != 0) || errno == ERANGE) {
		fprintf(stderr, "%s: '%s': invalid number\n", prog, s);
		status = 1;
		*out = v;
		return 0;
	}
	*out = v;
	return 1;
}

static double parse_float_arg(const char* s) {
	if(s == NULL) return 0.0;
	char* endp = NULL;
	double v = strtod(s, &endp);
	if(endp == s || (endp && *endp != 0)) {
		fprintf(stderr, "%s: '%s': invalid number\n", prog, s);
		status = 1;
	}
	return v;
}

int main(int argc, char** argv) {
	int i = 1;
	if(i < argc && strcmp(argv[i], "--") == 0) i++;
	else if(i < argc && strcmp(argv[i], "--help") == 0) { usage(stdout); return 0; }
	else if(i < argc && strcmp(argv[i], "--version") == 0) { printf("printf (EwokOS clitools) 1.0\n"); return 0; }
	if(i >= argc) { usage(stderr); return 1; }
	const char* fmt = argv[i++];
	int argi = i;
	int first_pass = 1;
	do {
		int consumed = 0;
		const char* p = fmt;
		while(*p && !stop_output) {
			if(*p != '%') {
				if(*p == '\\') {
					p++;
					int c = decode_escape(&p);
					if(c >= 0) emit_char(c);
				}
				else {
					emit_char((unsigned char)*p++);
				}
				continue;
			}
			p++;
			if(*p == '%') { emit_char('%'); p++; continue; }
			/* parse flags */
			char spec[64];
			size_t sl = 0;
			spec[sl++] = '%';
			while(*p && strchr("-+ #0'", *p)) {
				if(*p != '\'') spec[sl++] = *p;
				p++;
			}
			/* width */
			int width = 0, has_width = 0;
			if(*p == '*') {
				p++;
				long long wv = 0;
				parse_int_arg(argi < argc ? argv[argi++] : NULL, &wv);
				width = (int)wv;
				consumed = 1;
				has_width = 1;
				if(width < 0) { if(sl < sizeof(spec)-1) spec[sl++] = '-'; width = -width; }
			}
			else if(isdigit((unsigned char)*p)) {
				char* endp;
				long w = strtol(p, &endp, 10);
				p = endp; width = (int)w; has_width = 1;
			}
			if(has_width) sl += (size_t)snprintf(spec + sl, sizeof(spec) - sl, "%d", width);
			int has_prec = 0, prec = 0;
			if(*p == '.') {
				p++;
				has_prec = 1;
				if(*p == '*') { p++; long long pv; parse_int_arg(argi < argc ? argv[argi++] : NULL, &pv); prec = (int)pv; consumed = 1; if(prec < 0) has_prec = 0; }
				else { char* endp; prec = (int)strtol(p, &endp, 10); p = endp; }
				if(has_prec) sl += (size_t)snprintf(spec + sl, sizeof(spec) - sl, ".%d", prec);
			}
			/* skip length modifiers */
			while(*p == 'h' || *p == 'l' || *p == 'L' || *p == 'z' || *p == 'j' || *p == 't') p++;
			char conv = *p ? *p++ : 0;
			if(conv == 0) break;
			const char* arg = argi < argc ? argv[argi++] : NULL;
			consumed = 1;
			if(conv == 's') {
				const char* s = arg ? arg : "";
				spec[sl++] = 's'; spec[sl] = 0;
				int n = snprintf(NULL, 0, spec, s);
				if(n > 0) {
					char* tmp = (char*)ct_xmalloc((size_t)n + 1);
					snprintf(tmp, (size_t)n + 1, spec, s);
					fwrite(tmp, 1, (size_t)n, stdout);
					free(tmp);
				}
			}
			else if(conv == 'b') {
				CtBuf b;
				ct_buf_init(&b);
				const char* q = arg ? arg : "";
				while(*q) {
					if(*q == '\\') { q++; int c = decode_escape(&q); if(c == -1) break; if(c >= 0) ct_buf_addc(&b, (char)c); }
					else ct_buf_addc(&b, *q++);
				}
				spec[sl++] = 's'; spec[sl] = 0;
				int n = snprintf(NULL, 0, spec, b.data);
				if(n > 0) {
					char* tmp = (char*)ct_xmalloc((size_t)n + 1);
					snprintf(tmp, (size_t)n + 1, spec, b.data);
					fwrite(tmp, 1, (size_t)n, stdout);
					free(tmp);
				}
				ct_buf_free(&b);
			}
			else if(conv == 'c') {
				char c = (arg && arg[0]) ? arg[0] : 0;
				if(c == 0) {
					if(arg == NULL || arg[0] == 0) {
						/* GNU printf prints nothing for empty argument */
					}
				}
				else {
					spec[sl++] = 'c'; spec[sl] = 0;
					int n = snprintf(NULL, 0, spec, c);
					if(n > 0) { char* tmp = (char*)ct_xmalloc((size_t)n + 1); snprintf(tmp, (size_t)n + 1, spec, c); fwrite(tmp, 1, (size_t)n, stdout); free(tmp); }
				}
			}
			else if(conv == 'd' || conv == 'i' || conv == 'o' || conv == 'u' || conv == 'x' || conv == 'X') {
				long long v;
				parse_int_arg(arg, &v);
				spec[sl++] = 'l'; spec[sl++] = 'l'; spec[sl++] = conv; spec[sl] = 0;
				int n = snprintf(NULL, 0, spec, v);
				if(n > 0) { char* tmp = (char*)ct_xmalloc((size_t)n + 1); snprintf(tmp, (size_t)n + 1, spec, v); fwrite(tmp, 1, (size_t)n, stdout); free(tmp); }
			}
			else if(conv == 'f' || conv == 'F' || conv == 'e' || conv == 'E' || conv == 'g' || conv == 'G') {
				double v = parse_float_arg(arg);
				spec[sl++] = conv; spec[sl] = 0;
				int n = snprintf(NULL, 0, spec, v);
				if(n > 0) { char* tmp = (char*)ct_xmalloc((size_t)n + 1); snprintf(tmp, (size_t)n + 1, spec, v); fwrite(tmp, 1, (size_t)n, stdout); free(tmp); }
			}
			else {
				fprintf(stderr, "%s: invalid conversion '%%%c'\n", prog, conv);
				status = 1;
				break;
			}
		}
		if(fflush(stdout) != 0) status = 1;
		int had_args = argi < argc;
		if(!had_args || consumed == 0 || stop_output)
			break;
		void* unused = NULL; (void)unused;
		first_pass = 0;
		(void)first_pass;
	} while(argi < argc);
	return status;
}
