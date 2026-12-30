/* free - display amount of free and used memory in the system (EwokOS sys_state). */
#include <clitools.h>
#include <unistd.h>
#include <ewoksys/syscall.h>
#include <ewoksys/sys.h>
#include <sysinfo.h>
#include <ctype.h>

static const char* prog = "free";

static void usage(FILE* out) {
	fprintf(out, "Usage: free [OPTION]...\n");
	fprintf(out, "  -b, --bytes         show output in bytes\n");
	fprintf(out, "  -k, --kibi          show output in kibibytes (default)\n");
	fprintf(out, "  -m, --mebi          show output in mebibytes\n");
	fprintf(out, "  -g, --gibi          show output in gibibytes\n");
	fprintf(out, "  --kilo / --mega / --giga / --tera  show output in decimal units\n");
	fprintf(out, "  -h, --human         show human-readable output\n");
	fprintf(out, "  -t, --total         show Total line\n");
	fprintf(out, "  -s N, --seconds=N   repeat printing every N seconds\n");
	fprintf(out, "  -c N, --count=N     print N times\n");
	fprintf(out, "  -w, --wide          wide output (accepted)\n");
	fprintf(out, "  -l, --lohi          low/high memory details (accepted)\n");
	fprintf(out, "      --help / --version\n");
}

typedef struct {
	unsigned long long total, used, freeb, shared, buffcache, available, dma, swap_total;
} MemInfo;

static void read_mem(MemInfo* m) {
	memset(m, 0, sizeof(*m));
	sys_info_t info;
	sys_state_t st;
	memset(&info, 0, sizeof(info));
	memset(&st, 0, sizeof(st));
	sys_get_sys_info(&info);
	syscall1(SYS_GET_SYS_STATE, (ewokos_addr_t)&st);
	unsigned long long span = (unsigned long long)(info.allocable_phy_mem_top - info.allocable_phy_mem_base);
	unsigned long long heap = (unsigned long long)st.allocable_ram;
	if(heap == 0 || heap > span) heap = span;
	unsigned long long kernel_span = (unsigned long long)(info.allocable_phy_mem_base - info.phy_offset);
	unsigned long long core = st.kernel_ram ? (unsigned long long)st.kernel_ram : kernel_span;
	unsigned long long managed = core + heap;
	unsigned long long freeb = (unsigned long long)st.mem.free + (unsigned long long)st.free_1k + (unsigned long long)st.mem.kfree;
	if(freeb > managed) freeb = managed;
	m->total = managed;
	m->freeb = freeb;
	m->used = managed - freeb;
	m->shared = (unsigned long long)st.mem.shared;
	m->dma = (unsigned long long)st.dma_used;
	m->buffcache = 0;
	m->available = freeb;
	m->swap_total = 0;
}

static void fmt_val(unsigned long long bytes, unsigned long long unit, int human, char* out, size_t outsz) {
	if(human) {
		static const char* units[] = {"B", "Ki", "Mi", "Gi", "Ti", "Pi"};
		double v = (double)bytes;
		int u = 0;
		while(v >= 1024.0 && u < 5) { v /= 1024.0; u++; }
		if(u == 0) snprintf(out, outsz, "%lluB", bytes);
		else snprintf(out, outsz, "%.1f%s", v, units[u]);
		return;
	}
	if(unit <= 1) snprintf(out, outsz, "%llu", bytes);
	else snprintf(out, outsz, "%llu", bytes / unit);
}

static void print_row(const char* label, const MemInfo* m, unsigned long long unit, int human, int is_swap) {
	char t[32], u[32], f[32], s[32], b[32], a[32];
	if(is_swap) {
		memset(&m, 0, 0);
		fmt_val(0, unit, human, t, sizeof(t));
		fmt_val(0, unit, human, u, sizeof(u));
		fmt_val(0, unit, human, f, sizeof(f));
		fmt_val(0, unit, human, s, sizeof(s));
		fmt_val(0, unit, human, b, sizeof(b));
		fmt_val(0, unit, human, a, sizeof(a));
	}
	else {
		fmt_val(m->total, unit, human, t, sizeof(t));
		fmt_val(m->used, unit, human, u, sizeof(u));
		fmt_val(m->freeb, unit, human, f, sizeof(f));
		fmt_val(m->shared, unit, human, s, sizeof(s));
		fmt_val(m->buffcache, unit, human, b, sizeof(b));
		fmt_val(m->available, unit, human, a, sizeof(a));
	}
	printf("%-7s %11s %11s %11s %11s %11s %11s\n", label, t, u, f, s, b, a);
}

int main(int argc, char** argv) {
	unsigned long long unit = 1024;
	int human = 0, total_flag = 0;
	int seconds = 0, count = 0;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("free (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--bytes") == 0) unit = 1;
		else if(strcmp(a, "--kibi") == 0) unit = 1024;
		else if(strcmp(a, "--mebi") == 0) unit = 1024 * 1024;
		else if(strcmp(a, "--gibi") == 0) unit = 1024 * 1024 * 1024;
		else if(strcmp(a, "--kilo") == 0) unit = 1000;
		else if(strcmp(a, "--mega") == 0) unit = 1000 * 1000;
		else if(strcmp(a, "--giga") == 0) unit = 1000 * 1000 * 1000;
		else if(strcmp(a, "--tera") == 0) unit = 1000000000ULL * 1000ULL;
		else if(strcmp(a, "--human") == 0) human = 1;
		else if(strcmp(a, "--total") == 0) total_flag = 1;
		else if(strcmp(a, "--wide") == 0 || strcmp(a, "--lohi") == 0) {
			/* accepted for compatibility */
		}
		else if(strncmp(a, "--seconds=", 10) == 0) seconds = atoi(a + 10);
		else if(strncmp(a, "--count=", 8) == 0) count = atoi(a + 8);
		else if(strcmp(a, "--seconds") == 0 || strcmp(a, "--count") == 0) {
			if(++i >= argc) { usage(stderr); return 2; }
			if(a[2] == 's') seconds = atoi(argv[i]);
			else count = atoi(argv[i]);
		}
		else if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == 'b') unit = 1;
				else if(c == 'k') unit = 1024;
				else if(c == 'm') unit = 1024 * 1024;
				else if(c == 'g') unit = 1024 * 1024 * 1024;
				else if(c == 'h') human = 1;
				else if(c == 't') total_flag = 1;
				else if(c == 'w' || c == 'l') { }
				else if(c == 's' || c == 'c') {
					const char* v;
					if(*p) { v = p; p += strlen(p); }
					else { if(++i >= argc) { usage(stderr); return 2; } v = argv[i]; }
					if(c == 's') seconds = atoi(v);
					else count = atoi(v);
					break;
				}
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c); usage(stderr); return 2; }
			}
		}
		else {
			/* scale suffix argument like free -m? unsupported operand */
			fprintf(stderr, "%s: invalid option '%s'\n", prog, a);
			usage(stderr);
			return 2;
		}
	}
	if(seconds < 0) seconds = 0;
	if(count <= 0 && seconds > 0) count = 1;
	int iter = 0;
	for(;;) {
		MemInfo m;
		read_mem(&m);
		if(iter > 0) putchar('\n');
		printf("%-7s %11s %11s %11s %11s %11s %11s\n",
			"", "total", "used", "free", "shared", "buff/cache", "available");
		print_row("Mem:", &m, unit, human, 0);
		print_row("Swap:", &m, unit, human, 1);
		if(total_flag) {
			MemInfo tm = m;
			tm.total = m.total;
			tm.used = m.used;
			tm.freeb = m.freeb;
			tm.shared = m.shared;
			tm.buffcache = m.buffcache;
			tm.available = m.available;
			print_row("Total:", &tm, unit, human, 0);
		}
		fflush(stdout);
		iter++;
		if(count > 0 && iter >= count) break;
		if(seconds <= 0) {
			if(count <= 0) break;
			continue;
		}
		sleep((unsigned int)seconds);
	}
	return 0;
}
