/* comm - compare two sorted files line by line.
   Supports -1, -2, -3, --output-delimiter=STR, --help, --version. */
#include <clitools.h>

static const char* prog = "comm";

static void usage(FILE* out) {
	fprintf(out, "Usage: comm [OPTION]... FILE1 FILE2\n");
	fprintf(out, "Compare sorted files FILE1 and FILE2 line by line.\n");
	fprintf(out, "  -1                       suppress column 1 (lines unique to FILE1)\n");
	fprintf(out, "  -2                       suppress column 2 (lines unique to FILE2)\n");
	fprintf(out, "  -3                       suppress column 3 (lines that appear in both files)\n");
	fprintf(out, "  --output-delimiter=STR   separate columns with STR\n");
}

static FILE* open_input(const char* name, FILE* fallback) {
	if(strcmp(name, "-") == 0)
		return fallback;
	FILE* fp = fopen(name, "r");
	if(fp == NULL)
		fprintf(stderr, "%s: %s: %s\n", prog, name, strerror(errno));
	return fp;
}

int main(int argc, char** argv) {
	int s1 = 0, s2 = 0, s3 = 0;
	const char* delim = "\t";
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
		if(strcmp(a, "--version") == 0) { printf("comm (EwokOS clitools) 1.0\n"); return 0; }
		if(strncmp(a, "--output-delimiter=", 19) == 0) { delim = a + 19; continue; }
		if(strcmp(a, "--output-delimiter") == 0) {
			if(++i >= argc) { fprintf(stderr, "%s: option '--output-delimiter' requires an argument\n", prog); return 2; }
			delim = argv[i];
			continue;
		}
		if(a[0] == '-' && a[1] != 0) {
			const char* p = a + 1;
			int ok = 1;
			while(*p) {
				if(*p == '1') s1 = 1;
				else if(*p == '2') s2 = 1;
				else if(*p == '3') s3 = 1;
				else { ok = 0; break; }
				p++;
			}
			if(!ok) { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, *p); usage(stderr); return 2; }
			continue;
		}
		if(nf < 2) files[nf++] = a;
		else { fprintf(stderr, "%s: extra operand '%s'\n", prog, a); return 2; }
	}
	if(nf < 2) {
		fprintf(stderr, "%s: missing operand\n", prog);
		usage(stderr);
		return 2;
	}
	FILE* f1 = open_input(files[0], stdin);
	if(f1 == NULL) return 2;
	FILE* f2 = open_input(files[1], stdin);
	if(f2 == NULL) { if(f1 != stdin) fclose(f1); return 2; }

	char* a = ct_readline(f1, NULL);
	char* b = ct_readline(f2, NULL);
	if(a) ct_chomp(a, NULL);
	if(b) ct_chomp(b, NULL);
	int status = 0;
	while(a != NULL || b != NULL) {
		int cmp;
		if(a == NULL) cmp = 1;
		else if(b == NULL) cmp = -1;
		else cmp = strcmp(a, b);

		if(cmp == 0) {
			if(!s3) {
				if(!s1) fputs(delim, stdout);
				if(!s2) fputs(delim, stdout);
				fputs(a, stdout);
				fputc('\n', stdout);
			}
			free(a); free(b);
			a = ct_readline(f1, NULL);
			b = ct_readline(f2, NULL);
			if(a) ct_chomp(a, NULL);
			if(b) ct_chomp(b, NULL);
		}
		else if(cmp < 0) {
			if(!s1) { fputs(a, stdout); fputc('\n', stdout); }
			free(a);
			a = ct_readline(f1, NULL);
			if(a) ct_chomp(a, NULL);
		}
		else {
			if(!s2) {
				if(!s1) fputs(delim, stdout);
				fputs(b, stdout);
				fputc('\n', stdout);
			}
			free(b);
			b = ct_readline(f2, NULL);
			if(b) ct_chomp(b, NULL);
		}
	}
	if(f1 != stdin) fclose(f1);
	if(f2 != stdin) fclose(f2);
	return status;
}
