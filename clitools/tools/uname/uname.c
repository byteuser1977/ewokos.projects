/* uname - print system information. */
#include <clitools.h>
#include <sys/utsname.h>

static const char* prog = "uname";

static void usage(FILE* out) {
	fprintf(out, "Usage: uname [OPTION]...\n");
	fprintf(out, "  -a, --all                 print all information\n");
	fprintf(out, "  -s, --kernel-name         print the kernel name\n");
	fprintf(out, "  -n, --nodename            print the network node hostname\n");
	fprintf(out, "  -r, --kernel-release      print the kernel release\n");
	fprintf(out, "  -v, --kernel-version      print the kernel version\n");
	fprintf(out, "  -m, --machine             print the machine hardware name\n");
	fprintf(out, "  -p, --processor           print the processor type\n");
	fprintf(out, "  -i, --hardware-platform   print the hardware platform\n");
	fprintf(out, "  -o, --operating-system    print the operating system\n");
	fprintf(out, "      --help / --version\n");
}

int main(int argc, char** argv) {
	int f_all = 0, f_s = 0, f_n = 0, f_r = 0, f_v = 0, f_m = 0, f_p = 0, f_i = 0, f_o = 0;
	int any = 0;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("uname (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--all") == 0) { f_all = 1; any = 1; }
		else if(strcmp(a, "--kernel-name") == 0) { f_s = 1; any = 1; }
		else if(strcmp(a, "--nodename") == 0) { f_n = 1; any = 1; }
		else if(strcmp(a, "--kernel-release") == 0) { f_r = 1; any = 1; }
		else if(strcmp(a, "--kernel-version") == 0) { f_v = 1; any = 1; }
		else if(strcmp(a, "--machine") == 0) { f_m = 1; any = 1; }
		else if(strcmp(a, "--processor") == 0) { f_p = 1; any = 1; }
		else if(strcmp(a, "--hardware-platform") == 0) { f_i = 1; any = 1; }
		else if(strcmp(a, "--operating-system") == 0) { f_o = 1; any = 1; }
		else if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				any = 1;
				if(c == 'a') f_all = 1;
				else if(c == 's') f_s = 1;
				else if(c == 'n') f_n = 1;
				else if(c == 'r') f_r = 1;
				else if(c == 'v') f_v = 1;
				else if(c == 'm') f_m = 1;
				else if(c == 'p') f_p = 1;
				else if(c == 'i') f_i = 1;
				else if(c == 'o') f_o = 1;
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c); usage(stderr); return 2; }
			}
		}
		else { fprintf(stderr, "%s: extra operand '%s'\n", prog, a); return 2; }
	}
	struct utsname u;
	memset(&u, 0, sizeof(u));
	uname(&u);
	if(!any) f_s = 1;
	if(f_all) { f_s = f_n = f_r = f_v = f_m = f_p = f_i = f_o = 1; }
	const char* vals[8];
	vals[0] = f_s ? u.sysname : NULL;
	vals[1] = f_n ? u.nodename : NULL;
	vals[2] = f_r ? u.release : NULL;
	vals[3] = f_v ? u.version : NULL;
	vals[4] = f_m ? u.machine : NULL;
	vals[5] = f_p ? u.machine : NULL;
	vals[6] = f_i ? "unknown" : NULL;
	vals[7] = f_o ? "EwokOS" : NULL;
	int first = 1;
	for(i = 0; i < 8; i++) {
		if(vals[i] == NULL) continue;
		if(!first) putchar(' ');
		fputs(vals[i], stdout);
		first = 0;
	}
	putchar('\n');
	return 0;
}
