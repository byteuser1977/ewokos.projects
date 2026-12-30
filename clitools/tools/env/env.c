/* env - run a program in a modified environment, or print the environment.
   Supports -i/--ignore-environment, -u/--unset=NAME, -C/--chdir=DIR. */
#include <clitools.h>
#include <unistd.h>
#include <errno.h>

extern char** environ;

static const char* prog = "env";

static void usage(FILE* out) {
	fprintf(out, "Usage: env [OPTION]... [-] [NAME=VALUE]... [COMMAND [ARG]...]\n");
	fprintf(out, "  -i, --ignore-environment  start with an empty environment\n");
	fprintf(out, "  -u, --unset=NAME          remove variable from the environment\n");
	fprintf(out, "  -C, --chdir=DIR           change working directory to DIR\n");
	fprintf(out, "      --help / --version\n");
}

typedef struct {
	char** items;
	int n;
	int cap;
} EnvList;

static void env_init(EnvList* e) {
	e->cap = 16;
	e->n = 0;
	e->items = (char**)ct_xcalloc((size_t)e->cap + 1, sizeof(char*));
}
static void env_add_owned(EnvList* e, char* s) {
	if(e->n + 1 >= e->cap) {
		e->cap *= 2;
		e->items = (char**)ct_xrealloc(e->items, (size_t)e->cap * sizeof(char*));
	}
	e->items[e->n++] = s;
	e->items[e->n] = NULL;
}
static void env_add(EnvList* e, const char* s) {
	env_add_owned(e, ct_xstrdup(s));
}
static int env_name_match(const char* entry, const char* name) {
	size_t n = strlen(name);
	return strncmp(entry, name, n) == 0 && entry[n] == '=';
}
static void env_unset(EnvList* e, const char* name) {
	int i = 0;
	while(i < e->n) {
		if(env_name_match(e->items[i], name)) {
			free(e->items[i]);
			memmove(&e->items[i], &e->items[i + 1], (size_t)(e->n - i) * sizeof(char*));
			e->n--;
		}
		else i++;
	}
	e->items[e->n] = NULL;
}
static void env_set(EnvList* e, const char* name, const char* value) {
	CtBuf b;
	ct_buf_init(&b);
	ct_buf_add(&b, name);
	ct_buf_addc(&b, '=');
	ct_buf_add(&b, value);
	int i;
	for(i = 0; i < e->n; i++) {
		if(env_name_match(e->items[i], name)) {
			free(e->items[i]);
			e->items[i] = b.data;
			return;
		}
	}
	env_add_owned(e, b.data);
}
static void env_free(EnvList* e) {
	int i;
	for(i = 0; i < e->n; i++) free(e->items[i]);
	free(e->items);
	e->items = NULL;
	e->n = e->cap = 0;
}

int main(int argc, char** argv) {
	int ignore = 0;
	const char* chdir_dir = NULL;
	const char** unsets = (const char**)ct_xcalloc((size_t)argc + 2, sizeof(char*));
	int nunsets = 0;
	int i = 1;
	int stop_opts = 0;
	while(i < argc && !stop_opts) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) { i++; break; }
		if(strcmp(a, "-") == 0) { ignore = 1; i++; continue; }
		if(strcmp(a, "--help") == 0) { usage(stdout); free(unsets); return 0; }
		if(strcmp(a, "--version") == 0) { printf("env (EwokOS clitools) 1.0\n"); free(unsets); return 0; }
		if(strcmp(a, "--ignore-environment") == 0) { ignore = 1; i++; continue; }
		if(strncmp(a, "--unset=", 8) == 0) {
			unsets[nunsets++] = a + 8;
			i++;
			continue;
		}
		if(strcmp(a, "--unset") == 0) {
			if(++i >= argc) { fprintf(stderr, "%s: option '--unset' requires an argument\n", prog); free(unsets); return 125; }
			unsets[nunsets++] = argv[i++];
			continue;
		}
		if(strncmp(a, "--chdir=", 8) == 0) {
			chdir_dir = a + 8;
			i++;
			continue;
		}
		if(strcmp(a, "--chdir") == 0) {
			if(++i >= argc) { fprintf(stderr, "%s: option '--chdir' requires an argument\n", prog); free(unsets); return 125; }
			chdir_dir = argv[i++];
			continue;
		}
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == 'i') ignore = 1;
				else if(c == 'u') {
					const char* v;
					if(*p) { v = p; p += strlen(p); }
					else { if(++i >= argc) { fprintf(stderr, "%s: option requires an argument -- 'u'\n", prog); free(unsets); return 125; } v = argv[i]; }
					unsets[nunsets++] = v;
					break;
				}
				else if(c == 'C') {
					const char* v;
					if(*p) { v = p; p += strlen(p); }
					else { if(++i >= argc) { fprintf(stderr, "%s: option requires an argument -- 'C'\n", prog); free(unsets); return 125; } v = argv[i]; }
					chdir_dir = v;
					break;
				}
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c); usage(stderr); free(unsets); return 125; }
			}
			i++;
			continue;
		}
		break;
	}
	/* leading NAME=VALUE assignments */
	const char** assigns = (const char**)ct_xcalloc((size_t)argc + 2, sizeof(char*));
	int nassigns = 0;
	while(i < argc) {
		const char* a = argv[i];
		const char* eq = strchr(a, '=');
		if(eq == NULL || eq == a) break;
		/* validate name has no extra '='? first '=' splits */
		assigns[nassigns++] = a;
		i++;
	}
	int cmd_idx = i;
	EnvList env;
	env_init(&env);
	if(!ignore && environ != NULL) {
		char** ep;
		for(ep = environ; *ep != NULL; ep++) env_add(&env, *ep);
	}
	for(i = 0; i < nunsets; i++) env_unset(&env, unsets[i]);
	for(i = 0; i < nassigns; i++) {
		const char* a = assigns[i];
		const char* eq = strchr(a, '=');
		char* name = ct_xstrndup(a, (size_t)(eq - a));
		env_set(&env, name, eq + 1);
		free(name);
	}
	free(unsets);
	free(assigns);
	if(cmd_idx >= argc) {
		for(i = 0; i < env.n; i++) printf("%s\n", env.items[i]);
		env_free(&env);
		return 0;
	}
	if(chdir_dir != NULL) {
		if(chdir(chdir_dir) != 0) {
			fprintf(stderr, "%s: cannot change directory to '%s': %s\n", prog, chdir_dir, strerror(errno));
			env_free(&env);
			return 125;
		}
	}
	environ = env.items;
	execvp(argv[cmd_idx], &argv[cmd_idx]);
	int err = errno;
	fprintf(stderr, "%s: '%s': %s\n", prog, argv[cmd_idx], strerror(err));
	env_free(&env);
	return err == ENOENT ? 127 : 126;
}
