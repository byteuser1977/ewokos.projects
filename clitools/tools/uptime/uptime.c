/* uptime - tell how long the system has been running. */
#include <clitools.h>
#include <unistd.h>
#include <ewoksys/syscall.h>
#include <ewoksys/sys.h>
#include <sysinfo.h>
#include <time.h>

static const char* prog = "uptime";

static void usage(FILE* out) {
	fprintf(out, "Usage: uptime [OPTION]...\n");
	fprintf(out, "  -p, --pretty   show uptime in pretty format\n");
	fprintf(out, "  -s, --since    system up since\n");
	fprintf(out, "  -h, --help     display this help\n");
	fprintf(out, "  -V, --version  output version information\n");
}

static void pretty_uptime(unsigned long long secs, CtBuf* out) {
	unsigned long long years = secs / (365ULL * 86400ULL); secs %= 365ULL * 86400ULL;
	unsigned long long days = secs / 86400ULL; secs %= 86400ULL;
	unsigned long long hours = secs / 3600ULL; secs %= 3600ULL;
	unsigned long long mins = secs / 60ULL;
	unsigned long long sec = secs % 60ULL;
	int printed = 0;
	ct_buf_add(out, "up ");
	if(years > 0) {
		char b[64]; snprintf(b, sizeof(b), "%llu year%s", years, years == 1 ? "" : "s");
		ct_buf_add(out, b); printed = 1;
	}
	if(days > 0) {
		char b[64]; snprintf(b, sizeof(b), "%s%llu day%s", printed ? ", " : "", days, days == 1 ? "" : "s");
		ct_buf_add(out, b); printed = 1;
	}
	if(hours > 0) {
		char b[64]; snprintf(b, sizeof(b), "%s%llu hour%s", printed ? ", " : "", hours, hours == 1 ? "" : "s");
		ct_buf_add(out, b); printed = 1;
	}
	if(mins > 0) {
		char b[64]; snprintf(b, sizeof(b), "%s%llu minute%s", printed ? ", " : "", mins, mins == 1 ? "" : "s");
		ct_buf_add(out, b); printed = 1;
	}
	if(!printed) {
		char b[64]; snprintf(b, sizeof(b), "%llu second%s", sec, sec == 1 ? "" : "s");
		ct_buf_add(out, b);
	}
}

int main(int argc, char** argv) {
	int pretty = 0, since = 0, i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0 || strcmp(a, "-V") == 0) { printf("uptime (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--pretty") == 0) pretty = 1;
		else if(strcmp(a, "--since") == 0) since = 1;
		else if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				if(*p == 'p') pretty = 1;
				else if(*p == 's') since = 1;
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, *p); usage(stderr); return 2; }
				p++;
			}
		}
		else { fprintf(stderr, "%s: extra operand '%s'\n", prog, a); return 2; }
	}
	sys_state_t st;
	memset(&st, 0, sizeof(st));
	syscall1(SYS_GET_SYS_STATE, (ewokos_addr_t)&st);
	unsigned long long up = (unsigned long long)(st.kernel_usec / 1000000ULL);
	time_t now = time(NULL);
	if(since) {
		time_t boot = now - (time_t)up;
		struct tm* tm = localtime(&boot);
		if(tm) {
			char buf[64];
			strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", tm);
			printf("%s\n", buf);
		}
		return 0;
	}
	if(pretty) {
		CtBuf out;
		ct_buf_init(&out);
		pretty_uptime(up, &out);
		printf("%s\n", out.data);
		ct_buf_free(&out);
		return 0;
	}
	struct tm* tm = localtime(&now);
	char timebuf[32];
	if(tm) strftime(timebuf, sizeof(timebuf), "%H:%M:%S", tm);
	else snprintf(timebuf, sizeof(timebuf), "--:--:--");
	unsigned long long days = up / 86400ULL;
	unsigned long long rem = up % 86400ULL;
	unsigned long long hours = rem / 3600ULL;
	unsigned long long mins = (rem % 3600ULL) / 60ULL;
	printf(" %s up ", timebuf);
	if(days > 0) printf("%llu day%s, %2llu:%02llu", days, days == 1 ? "" : "s", hours, mins);
	else if(hours > 0) printf("%2llu:%02llu", hours, mins);
	else printf("%llu min", mins);
	sys_info_t info;
	memset(&info, 0, sizeof(info));
	sys_get_sys_info(&info);
	double load = 0.0;
	unsigned int cores = info.cores;
	if(cores > SYS_INFO_MAX_CORES) cores = SYS_INFO_MAX_CORES;
	for(unsigned int c = 0; c < cores; c++) {
		uint32_t idle = info.core_idles[c];
		if(idle > 1000000u) idle = 1000000u;
		load += 1.0 - (double)idle / 1000000.0;
	}
	if(load < 0.0) load = 0.0;
	printf(",  1 user,  load average: %.2f, %.2f, %.2f\n", load, load, load);
	return 0;
}
