/* tee - read stdin and write to stdout and files.
   Implements GNU tee common options: -a/--append, -i/--ignore-interrupts. */
#include <clitools.h>
#include <signal.h>

static const char* prog = "tee";

static void usage(FILE* out) {
	fprintf(out, "Usage: tee [OPTION]... [FILE]...\n");
	fprintf(out, "Copy standard input to each FILE, and also to standard output.\n");
	fprintf(out, "  -a, --append              append to the given FILEs, do not overwrite\n");
	fprintf(out, "  -i, --ignore-interrupts   ignore interrupt signals\n");
	fprintf(out, "      --help                display this help and exit\n");
	fprintf(out, "      --version             output version information and exit\n");
}

int main(int argc, char** argv) {
	int append = 0;
	int i;
	int nfiles = 0;
	const char** files = (const char**)ct_xcalloc((size_t)argc + 1, sizeof(char*));
	int status = 0;

	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++)
				files[nfiles++] = argv[i];
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("tee (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--append") == 0) { append = 1; continue; }
		if(strcmp(a, "--ignore-interrupts") == 0) { signal(SIGINT, SIG_IGN); continue; }
		if(a[0] == '-' && a[1] != 0) {
			const char* p = a + 1;
			int ok = 1;
			while(*p) {
				if(*p == 'a') append = 1;
				else if(*p == 'i') signal(SIGINT, SIG_IGN);
				else { ok = 0; break; }
				p++;
			}
			if(!ok) {
				fprintf(stderr, "%s: invalid option -- '%c'\n", prog, *p);
				usage(stderr);
				return 1;
			}
			continue;
		}
		files[nfiles++] = a;
	}

	FILE** fps = (FILE**)ct_xcalloc((size_t)(nfiles + 1), sizeof(FILE*));
	int* used = (int*)ct_xcalloc((size_t)(nfiles + 1), sizeof(int));
	int k;
	for(k = 0; k < nfiles; k++) {
		if(strcmp(files[k], "-") == 0)
			continue;
		fps[k] = fopen(files[k], append ? "ab" : "wb");
		if(fps[k] == NULL) {
			fprintf(stderr, "%s: %s: %s\n", prog, files[k], strerror(errno));
			status = 1;
		}
		else
			used[k] = 1;
	}

	{
		char buf[8192];
		size_t n;
		while((n = fread(buf, 1, sizeof(buf), stdin)) > 0) {
			if(fwrite(buf, 1, n, stdout) != n) {
				fprintf(stderr, "%s: write error: %s\n", prog, strerror(errno));
				status = 1;
			}
			for(k = 0; k < nfiles; k++) {
				if(!used[k])
					continue;
				if(fwrite(buf, 1, n, fps[k]) != n) {
					fprintf(stderr, "%s: %s: write error: %s\n", prog, files[k], strerror(errno));
					used[k] = 0;
					status = 1;
				}
			}
		}
		if(ferror(stdin)) {
			fprintf(stderr, "%s: read error: %s\n", prog, strerror(errno));
			status = 1;
		}
	}
	fflush(stdout);
	for(k = 0; k < nfiles; k++) {
		if(used[k] && fclose(fps[k]) != 0) {
			fprintf(stderr, "%s: %s: write error: %s\n", prog, files[k], strerror(errno));
			status = 1;
		}
	}
	free(fps);
	free(used);
	free(files);
	return status;
}
