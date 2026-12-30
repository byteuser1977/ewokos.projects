/* less - a simple pager with common less options and commands.
   Supports -N, -S, -R, -X, -F, -i, +cmd, +/pattern; interactive keys:
   space/f/b/d/u/j/k/arrows/g/G/q/n /=, and non-tty pass-through. */
#include <clitools.h>
#include <ctype.h>
#include <regex.h>
#include <termios.h>
#include <unistd.h>

static const char* prog = "less";

static void usage(FILE* out) {
	fprintf(out, "Usage: less [OPTION]... [FILE]...\n");
	fprintf(out, "View FILE (or standard input) one screen at a time.\n");
	fprintf(out, "  -N                 show line numbers\n");
	fprintf(out, "  -S                 chop long lines\n");
	fprintf(out, "  -R                 output raw control chars\n");
	fprintf(out, "  -F                 quit if content fits on one screen\n");
	fprintf(out, "  -i                 ignore case in searches\n");
	fprintf(out, "  +/PATTERN          search for PATTERN initially\n");
	fprintf(out, "  +N or +G           start at line N or at end\n");
	fprintf(out, "  -X                 do not termcap init/deinit\n");
	fprintf(out, "  --help / --version\n");
}

typedef struct {
	char** lines;
	int n, cap;
} Doc;

static void doc_push(Doc* d, char* line) {
	if(d->n == d->cap) {
		d->cap = d->cap == 0 ? 256 : d->cap * 2;
		d->lines = (char**)ct_xrealloc(d->lines, (size_t)d->cap * sizeof(char*));
	}
	d->lines[d->n++] = line;
}

static void read_doc(FILE* fp, Doc* d) {
	char* raw;
	size_t len;
	while((raw = ct_readline(fp, &len)) != NULL) {
		ct_chomp(raw, &len);
		doc_push(d, raw);
	}
}

static int g_show_numbers = 0;
static int g_chop = 0;
static int g_ignore_case = 0;

static void print_line(const char* s, int lineno, int maxcols) {
	if(g_show_numbers)
		printf("%6d  ", lineno + 1);
	if(maxcols > 0 && (int)strlen(s) > maxcols) {
		/* display at most maxcols bytes (leave room for newline) */
		int n = maxcols - (g_show_numbers ? 8 : 0);
		if(n < 1) n = 1;
		fwrite(s, 1, (size_t)n, stdout);
	}
	else
		fputs(s, stdout);
	fputc('\n', stdout);
}

static int read_key(void) {
	unsigned char c;
	ssize_t r = read(STDIN_FILENO, &c, 1);
	if(r <= 0) return -1;
	return c;
}

static void read_escape_key(int* key) {
	int c = read_key();
	if(c != '[' && c != 'O') return;
	int c2 = read_key();
	if(c2 == 'A') *key = 'k';
	else if(c2 == 'B') *key = 'j';
	else if(c2 == 'H') *key = 'g';
	else if(c2 == 'F') *key = 'G';
	else if(c2 >= '0' && c2 <= '9') {
		int c3 = read_key();
		if(c3 == '~') {
			int num = c2 - '0';
			if(num == 5) *key = 'b';
			else if(num == 6) *key = ' ';
			else if(num == 1 || num == 7) *key = 'g';
			else if(num == 4 || num == 8) *key = 'G';
		}
	}
}

static int search_doc(const Doc* d, int from, const char* pat) {
	regex_t re;
	int flags = g_ignore_case ? REG_ICASE : 0;
	if(regcomp(&re, pat, flags) != 0) {
		fprintf(stderr, "%s: invalid pattern\n", prog);
		return -1;
	}
	int i;
	int found = -1;
	for(i = from; i < d->n; i++) {
		if(regexec(&re, d->lines[i], 0, NULL, 0) == 0) {
			found = i;
			break;
		}
	}
	regfree(&re);
	return found;
}

int main(int argc, char** argv) {
	int quit_if_one = 0;
	const char* init_cmd = NULL;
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
		if(strcmp(a, "--version") == 0) { printf("less (EwokOS clitools) 1.0\n"); return 0; }
		if(a[0] == '+' && a[1] != 0) { init_cmd = a + 1; continue; }
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == 'N') g_show_numbers = 1;
				else if(c == 'S') g_chop = 1;
				else if(c == 'R') { }
				else if(c == 'X') { }
				else if(c == 'F') quit_if_one = 1;
				else if(c == 'i') g_ignore_case = 1;
				else if(c == 'M' || c == 'E' || c == 'f' || c == 'n') { }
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
	Doc d;
	memset(&d, 0, sizeof(d));
	if(nfiles == 0) files[nfiles++] = "-";
	int status = 0;
	for(i = 0; i < nfiles; i++) {
		FILE* fp = stdin;
		if(strcmp(files[i], "-") != 0) {
			fp = fopen(files[i], "r");
			if(fp == NULL) {
				fprintf(stderr, "%s: %s: %s\n", prog, files[i], strerror(errno));
				status = 1;
				continue;
			}
		}
		read_doc(fp, &d);
		if(fp != stdin) fclose(fp);
	}
	if(d.n == 0) {
		free(d.lines);
		return status;
	}

	int rows = 24;
	int cols = 80;
	const char* env = getenv("LINES");
	if(env && atoi(env) > 2) rows = atoi(env);
	env = getenv("COLUMNS");
	if(env && atoi(env) > 4) cols = atoi(env);
	int page_rows = rows - 1;
	if(page_rows < 1) page_rows = 1;

	int top = 0;
	const char* search_pat = NULL;
	if(init_cmd != NULL) {
		if(init_cmd[0] == '/') { search_pat = init_cmd + 1; }
		else if(strcmp(init_cmd, "G") == 0) top = d.n > page_rows ? d.n - page_rows : 0;
		else if(isdigit((unsigned char)init_cmd[0])) {
			int ln = atoi(init_cmd);
			top = ln > 0 ? ln - 1 : 0;
		}
	}
	if(!isatty(STDOUT_FILENO) || !isatty(STDIN_FILENO)) {
		for(i = 0; i < d.n; i++)
			print_line(d.lines[i], i, 0);
		free(d.lines);
		return status;
	}
	if(quit_if_one && d.n <= page_rows) {
		for(i = 0; i < d.n; i++)
			print_line(d.lines[i], i, 0);
		free(d.lines);
		return status;
	}
	if(search_pat != NULL) {
		int f = search_doc(&d, 0, search_pat);
		if(f >= 0) top = f;
	}
	if(top > d.n - page_rows) top = d.n - page_rows;
	if(top < 0) top = 0;

	struct termios oldt, rawt;
	int have_term = 0;
	if(tcgetattr(STDIN_FILENO, &oldt) == 0) {
		have_term = 1;
		rawt = oldt;
		rawt.c_lflag &= ~(tcflag_t)(ICANON | ECHO);
		rawt.c_cc[VMIN] = 1;
		rawt.c_cc[VTIME] = 0;
		tcsetattr(STDIN_FILENO, TCSADRAIN, &rawt);
	}

	int running = 1;
	while(running) {
		printf("\033[H\033[2J");
		int r;
		for(r = 0; r < page_rows && top + r < d.n; r++)
			print_line(d.lines[top + r], top + r, g_chop ? cols : 0);
		printf("\033[%d;1H--More-- (%d/%d)", rows, top + r < d.n ? top + r + 1 : d.n, d.n);
		if(search_pat != NULL)
			printf(" /%s", search_pat);
		fflush(stdout);
		int key = read_key();
		if(key < 0) break;
		if(key == 27) read_escape_key(&key);
		if(key == 'q' || key == 'Q') { running = 0; break; }
		else if(key == ' ' || key == 'f') {
			top += page_rows;
			if(top > d.n - page_rows) top = d.n - page_rows;
			if(top < 0) top = 0;
		}
		else if(key == 'b') {
			top -= page_rows;
			if(top < 0) top = 0;
		}
		else if(key == 'd') {
			top += page_rows / 2;
			if(top > d.n - page_rows) top = d.n - page_rows;
			if(top < 0) top = 0;
		}
		else if(key == 'u') {
			top -= page_rows / 2;
			if(top < 0) top = 0;
		}
		else if(key == 'j' || key == '\n' || key == '\r') {
			top++;
			if(top > d.n - page_rows) top = d.n - page_rows;
			if(top < 0) top = 0;
		}
		else if(key == 'k') {
			top--;
			if(top < 0) top = 0;
		}
		else if(key == 'g') { top = 0; }
		else if(key == 'G') { top = d.n > page_rows ? d.n - page_rows : 0; }
		else if(key == '/') {
			char pat[256];
			int n = 0;
			/* restore canonical for prompt */
			if(have_term) tcsetattr(STDIN_FILENO, TCSADRAIN, &oldt);
			printf("\033[%d;1H/", rows);
			fflush(stdout);
			int c;
			while((c = read_key()) >= 0 && c != '\n' && c != '\r') {
				if((c == 127 || c == 8) && n > 0) n--;
				else if(n < (int)sizeof(pat) - 1 && c >= 32 && c < 127) pat[n++] = (char)c;
			}
			pat[n] = 0;
			if(have_term) tcsetattr(STDIN_FILENO, TCSADRAIN, &rawt);
			if(n > 0) {
				free((void*)search_pat);
				search_pat = ct_xstrdup(pat);
				int f = search_doc(&d, top + 1 < d.n ? top + 1 : 0, search_pat);
				if(f < 0) f = search_doc(&d, 0, search_pat);
				if(f >= 0) top = f;
			}
		}
		else if(key == 'n' && search_pat != NULL) {
			int f = search_doc(&d, top + 1 < d.n ? top + 1 : 0, search_pat);
			if(f < 0) f = search_doc(&d, 0, search_pat);
			if(f >= 0) top = f;
		}
	}
	if(have_term) tcsetattr(STDIN_FILENO, TCSADRAIN, &oldt);
	printf("\033[H\033[2J");
	fflush(stdout);
	for(i = 0; i < d.n; i++) free(d.lines[i]);
	free(d.lines);
	free(files);
	return status;
}
