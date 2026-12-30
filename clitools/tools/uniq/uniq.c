/* uniq - report or omit repeated lines.
   Options: -c -d -D -u -i -f N -s N -w N */
#include <clitools.h>
#include <ctype.h>

static const char* prog = "uniq";

static void usage(FILE* out) {
	fprintf(out, "Usage: uniq [OPTION]... [INPUT [OUTPUT]]\n");
	fprintf(out, "Filter adjacent matching lines from INPUT (or standard input).\n");
	fprintf(out, "  -c, --count       prefix lines by the number of occurrences\n");
	fprintf(out, "  -d, --repeated    only print duplicate lines, one for each group\n");
	fprintf(out, "  -D                print all duplicate lines\n");
	fprintf(out, "  -u, --unique      only print unique lines\n");
	fprintf(out, "  -i, --ignore-case ignore differences in case\n");
	fprintf(out, "  -f, --skip-fields=N  avoid comparing the first N fields\n");
	fprintf(out, "  -s, --skip-chars=N   avoid comparing the first N characters\n");
	fprintf(out, "  -w, --check-chars=N  compare no more than N characters in lines\n");
}

typedef struct {
	int count;
	int d_flag;
	int D_flag;
	int u_flag;
	int i_flag;
	int skip_fields;
	int skip_chars;
	int check_chars;
} Opts;

static char* make_key(const char* line, const Opts* o) {
	const char* p = line;
	if(o->skip_fields > 0) {
		int n = o->skip_fields;
		while(n > 0 && *p) {
			while(*p == ' ' || *p == '\t')
				p++;
			if(!*p) break;
			while(*p && *p != ' ' && *p != '\t')
				p++;
			n--;
		}
		while(*p == ' ' || *p == '\t')
			p++;
	}
	if(o->skip_chars > 0) {
		int n = o->skip_chars;
		while(n > 0 && *p) { p++; n--; }
	}
	size_t len = strlen(p);
	if(o->check_chars >= 0 && len > (size_t)o->check_chars)
		len = (size_t)o->check_chars;
	char* key = (char*)ct_xmalloc(len + 1);
	size_t i;
	for(i = 0; i < len; i++)
		key[i] = (char)(o->i_flag ? tolower((unsigned char)p[i]) : (unsigned char)p[i]);
	key[len] = 0;
	return key;
}

typedef struct {
	char** lines;
	int count;
} Group;

static void handle_group(const Group* g, const Opts* o, FILE* out) {
	int n = g->count;
	if(n <= 0) return;
	int show_all = 0;
	int show_one = 0;
	if(o->D_flag) {
		if(n > 1) show_all = 1;
	}
	else if(o->d_flag) {
		if(n > 1) show_one = 1;
	}
	else if(o->u_flag) {
		if(n == 1) show_one = 1;
	}
	else
		show_one = 1;
	if(show_all || show_one) {
		int limit = show_all ? n : 1;
		int i;
		for(i = 0; i < limit; i++) {
			if(o->count)
				fprintf(out, "%7d %s\n", n, g->lines[i]);
			else
				fprintf(out, "%s\n", g->lines[i]);
		}
	}
}

static void group_free(Group* g) {
	int i;
	for(i = 0; i < g->count; i++)
		free(g->lines[i]);
	free(g->lines);
	g->lines = NULL;
	g->count = 0;
}

int main(int argc, char** argv) {
	Opts o = {0, 0, 0, 0, 0, 0, 0, -1};
	o.count = 0;
	const char* in = NULL;
	const char* out = NULL;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) {
				if(in == NULL) in = argv[i];
				else if(out == NULL) out = argv[i];
				else { fprintf(stderr, "%s: extra operand '%s'\n", prog, argv[i]); return 1; }
			}
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("uniq (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--count") == 0) { o.count = 1; continue; }
		if(strcmp(a, "--repeated") == 0) { o.d_flag = 1; continue; }
		if(strcmp(a, "--unique") == 0) { o.u_flag = 1; continue; }
		if(strcmp(a, "--ignore-case") == 0) { o.i_flag = 1; continue; }
		if(strncmp(a, "--skip-fields=", 14) == 0) { o.skip_fields = atoi(a + 14); continue; }
		if(strncmp(a, "--skip-chars=", 13) == 0) { o.skip_chars = atoi(a + 13); continue; }
		if(strncmp(a, "--check-chars=", 14) == 0) { o.check_chars = atoi(a + 14); continue; }
		if(a[0] == '-' && a[1] != 0) {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == 'c') o.count = 1;
				else if(c == 'd') o.d_flag = 1;
				else if(c == 'D') o.D_flag = 1;
				else if(c == 'u') o.u_flag = 1;
				else if(c == 'i') o.i_flag = 1;
				else if(c == 'f' || c == 's' || c == 'w') {
					const char* val;
					if(*p) { val = p; p += strlen(p); }
					else {
						if(i + 1 >= argc) { fprintf(stderr, "%s: option requires an argument -- '%c'\n", prog, c); return 1; }
						val = argv[++i];
					}
					int num = atoi(val);
					if(num < 0) num = 0;
					if(c == 'f') o.skip_fields = num;
					else if(c == 's') o.skip_chars = num;
					else o.check_chars = num;
				}
				else {
					fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c);
					usage(stderr);
					return 1;
				}
			}
			continue;
		}
		if(in == NULL) in = a;
		else if(out == NULL) out = a;
		else { fprintf(stderr, "%s: extra operand '%s'\n", prog, a); return 1; }
	}
	FILE* fi = stdin;
	if(in != NULL && strcmp(in, "-") != 0) {
		fi = fopen(in, "r");
		if(fi == NULL) { fprintf(stderr, "%s: %s: %s\n", prog, in, strerror(errno)); return 1; }
	}
	FILE* fo = stdout;
	if(out != NULL) {
		fo = fopen(out, "w");
		if(fo == NULL) {
			fprintf(stderr, "%s: %s: %s\n", prog, out, strerror(errno));
			if(fi != stdin) fclose(fi);
			return 1;
		}
	}

	Group g;
	g.lines = NULL;
	g.count = 0;
	int gcap = 0;
	char* prev_key = NULL;
	char* line;
	int status = 0;
	while((line = ct_readline(fi, NULL)) != NULL) {
		ct_chomp(line, NULL);
		char* key = make_key(line, &o);
		if(prev_key != NULL && strcmp(prev_key, key) == 0) {
			free(key);
		}
		else {
			handle_group(&g, &o, fo);
			group_free(&g);
			gcap = 0;
			free(prev_key);
			prev_key = key;
		}
		if(g.count == gcap) {
			gcap = gcap == 0 ? 8 : gcap * 2;
			g.lines = (char**)ct_xrealloc(g.lines, (size_t)gcap * sizeof(char*));
		}
		g.lines[g.count++] = ct_xstrdup(line);
		free(line);
	}
	handle_group(&g, &o, fo);
	group_free(&g);
	free(prev_key);
	if(fi != stdin) fclose(fi);
	if(fo != stdout) fclose(fo);
	return status;
}
