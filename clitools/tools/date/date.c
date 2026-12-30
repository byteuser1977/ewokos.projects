/* date - print or set the system date and time (GNU-like subset). */
#include <clitools.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <ctype.h>

static const char* prog = "date";

static void usage(FILE* out) {
	fprintf(out, "Usage: date [OPTION]... [+FORMAT]\n");
	fprintf(out, "  -d, --date=STRING      display time described by STRING\n");
	fprintf(out, "  -R, --rfc-email        output date and time in RFC 5322 format\n");
	fprintf(out, "  -r, --reference=FILE   display the last modification time of FILE\n");
	fprintf(out, "  -s, --set=STRING       set the time to that described by STRING\n");
	fprintf(out, "  -u, --utc, --universal print or set Coordinated Universal Time\n");
	fprintf(out, "  -I[FMT], --iso-8601[=FMT]  output ISO 8601 format (date|hours|minutes|seconds|ns)\n");
	fprintf(out, "      --rfc-3339=FMT     output RFC 3339 format (date|seconds|ns)\n");
	fprintf(out, "      --help / --version\n");
}

static int parse_uint_field(const char** pp, int min_digits, int max_digits, int* out) {
	const char* p = *pp;
	int v = 0, n = 0;
	while(n < max_digits && isdigit((unsigned char)*p)) {
		v = v * 10 + (*p - '0');
		p++; n++;
	}
	if(n < min_digits) return -1;
	*pp = p;
	*out = v;
	return 0;
}

static void trim_copy(const char* s, char* out, size_t n) {
	while(*s && isspace((unsigned char)*s)) s++;
	size_t l = strlen(s);
	while(l > 0 && isspace((unsigned char)s[l - 1])) l--;
	if(l >= n) l = n - 1;
	memcpy(out, s, l);
	out[l] = 0;
}

static int parse_relative(const char* s, time_t now, time_t* out) {
	/* [+-]N unit [ago] */
	const char* p = s;
	while(*p && isspace((unsigned char)*p)) p++;
	double sign = 1.0;
	if(*p == '+') p++;
	else if(*p == '-') { sign = -1.0; p++; }
	if(!isdigit((unsigned char)*p)) return -1;
	char* endp;
	double val = strtod(p, &endp);
	if(endp == p) return -1;
	p = endp;
	while(*p && isspace((unsigned char)*p)) p++;
	char unit[32];
	size_t ul = 0;
	while(*p && isalpha((unsigned char)*p) && ul + 1 < sizeof(unit)) unit[ul++] = (char)tolower((unsigned char)*p++);
	unit[ul] = 0;
	while(*p && isspace((unsigned char)*p)) p++;
	if(strncmp(p, "ago", 3) == 0) { sign = -sign; p += 3; }
	char* low = unit;
	double mult = 0;
	if(strcmp(low, "s") == 0 || strcmp(low, "sec") == 0 || strcmp(low, "secs") == 0 ||
		strcmp(low, "second") == 0 || strcmp(low, "seconds") == 0) mult = 1;
	else if(strcmp(low, "min") == 0 || strcmp(low, "mins") == 0 || strcmp(low, "minute") == 0 ||
		strcmp(low, "minutes") == 0) mult = 60;
	else if(strcmp(low, "h") == 0 || strcmp(low, "hr") == 0 || strcmp(low, "hrs") == 0 ||
		strcmp(low, "hour") == 0 || strcmp(low, "hours") == 0) mult = 3600;
	else if(strcmp(low, "d") == 0 || strcmp(low, "day") == 0 || strcmp(low, "days") == 0) mult = 86400;
	else if(strcmp(low, "w") == 0 || strcmp(low, "week") == 0 || strcmp(low, "weeks") == 0) mult = 7 * 86400;
	else if(strcmp(low, "month") == 0 || strcmp(low, "months") == 0) mult = 30 * 86400;
	else if(strcmp(low, "year") == 0 || strcmp(low, "years") == 0) mult = 365 * 86400;
	else return -1;
	*out = now + (time_t)(sign * val * mult);
	return 0;
}

/* Returns 0 on success; sets *out_time and optional nsec. */
static int parse_date_string(const char* input, int use_utc, time_t* out_time, long* out_nsec) {
	char buf[256];
	trim_copy(input, buf, sizeof(buf));
	if(out_nsec) *out_nsec = 0;
	if(buf[0] == 0) return -1;
	if(buf[0] == '@') {
		char* endp;
		double d = strtod(buf + 1, &endp);
		if(endp == buf + 1) return -1;
		time_t t = (time_t)d;
		if(out_nsec) {
			double frac = d - (double)t;
			if(frac < 0) frac = 0;
			*out_nsec = (long)(frac * 1e9 + 0.5);
			if(*out_nsec >= 1000000000L) { t++; *out_nsec -= 1000000000L; }
		}
		*out_time = t;
		return 0;
	}
	time_t now = time(NULL);
	if(strcmp(buf, "now") == 0) { *out_time = now; return 0; }
	if(strcmp(buf, "today") == 0) { *out_time = now; return 0; }
	if(strcmp(buf, "yesterday") == 0) { *out_time = now - 86400; return 0; }
	if(strcmp(buf, "tomorrow") == 0) { *out_time = now + 86400; return 0; }
	/* relative forms like "2 days ago", "+1 hour", "3 minutes" */
	if(parse_relative(buf, now, out_time) == 0) return 0;
	/* HH:MM[:SS] today */
	{
		const char* p = buf;
		int h, m, s = 0;
		if(parse_uint_field(&p, 1, 2, &h) == 0 && *p == ':') {
			p++;
			if(parse_uint_field(&p, 1, 2, &m) == 0) {
				if(*p == ':') {
					p++;
					if(parse_uint_field(&p, 1, 2, &s) != 0) return -1;
				}
				if(*p == 0) {
					time_t tnow = time(NULL);
					struct tm* lt = use_utc ? gmtime(&tnow) : localtime(&tnow);
					if(!lt) return -1;
					struct tm tm = *lt;
					tm.tm_hour = h; tm.tm_min = m; tm.tm_sec = s; tm.tm_isdst = -1;
					time_t t = use_utc ? timegm(&tm) : mktime(&tm);
					if(t == (time_t)-1) return -1;
					*out_time = t;
					return 0;
				}
			}
		}
	}
	/* ISO-ish YYYY-MM-DD or MM/DD/YYYY [T ]HH:MM[:SS] [Z|UTC|±HH[:MM]] */
	int Y = 0, M = 0, D = 0;
	const char* p = buf;
	int okdate = 0;
	if(parse_uint_field(&p, 4, 4, &Y) == 0 && (*p == '-' || *p == '/')) {
		p++;
		if(parse_uint_field(&p, 1, 2, &M) == 0 && (*p == '-' || *p == '/')) {
			p++;
			if(parse_uint_field(&p, 1, 2, &D) == 0) okdate = 1;
		}
	}
	if(!okdate) {
		p = buf;
		M = D = Y = 0;
		if(parse_uint_field(&p, 1, 2, &M) == 0 && *p == '/') {
			p++;
			if(parse_uint_field(&p, 1, 2, &D) == 0 && *p == '/') {
				p++;
				if(parse_uint_field(&p, 4, 4, &Y) == 0) okdate = 1;
			}
		}
	}
	if(!okdate) return -1;
	int h = 0, mi = 0, sec = 0;
	int have_tz = 0;
	long tz_off = 0; /* seconds east of UTC */
	if(*p == 'T' || *p == 't' || *p == ' ') {
		p++;
		if(parse_uint_field(&p, 1, 2, &h) != 0 || *p != ':') return -1;
		p++;
		if(parse_uint_field(&p, 1, 2, &mi) != 0) return -1;
		if(*p == ':') {
			p++;
			if(parse_uint_field(&p, 1, 2, &sec) != 0) return -1;
		}
		if(*p == '.') {
			p++;
			while(isdigit((unsigned char)*p)) p++;
		}
	}
	while(*p == ' ') p++;
	if(*p == 'Z' || *p == 'z') { have_tz = 1; tz_off = 0; p++; }
	else if(strncmp(p, "UTC", 3) == 0 || strncmp(p, "GMT", 3) == 0) { have_tz = 1; tz_off = 0; p += 3; }
	else if(*p == '+' || *p == '-') {
		int sign = (*p == '+') ? 1 : -1;
		p++;
		int oh = 0, om = 0;
		if(parse_uint_field(&p, 1, 2, &oh) != 0) return -1;
		if(*p == ':') p++;
		if(isdigit((unsigned char)*p)) {
			if(parse_uint_field(&p, 1, 2, &om) != 0) return -1;
		}
		else if(oh > 99) {
			/* +HHMM */
			om = oh % 100;
			oh = oh / 100;
		}
		have_tz = 1;
		tz_off = sign * (oh * 3600 + om * 60);
	}
	if(*p != 0) return -1;
	struct tm tm;
	memset(&tm, 0, sizeof(tm));
	tm.tm_year = Y - 1900;
	tm.tm_mon = M - 1;
	tm.tm_mday = D;
	tm.tm_hour = h;
	tm.tm_min = mi;
	tm.tm_sec = sec;
	tm.tm_isdst = -1;
	time_t t;
	if(have_tz || use_utc) {
		t = timegm(&tm);
		if(t != (time_t)-1 && have_tz) t -= tz_off;
	}
	else t = mktime(&tm);
	if(t == (time_t)-1) return -1;
	*out_time = t;
	return 0;
}

static void append_num(CtBuf* b, long long v, int width, char pad) {
	char tmp[32];
	snprintf(tmp, sizeof(tmp), "%lld", v < 0 ? -v : v);
	int len = (int)strlen(tmp);
	int neg = v < 0 ? 1 : 0;
	if(neg) ct_buf_addc(b, '-');
	for(int i = neg + len; i < width; i++) ct_buf_addc(b, pad);
	ct_buf_add(b, tmp);
}

static void append_str(CtBuf* b, const char* s) { ct_buf_add(b, s); }

static void format_date(CtBuf* b, const char* fmt, const struct tm* tmv, struct tm* tm_mut, time_t t,
		long nsec, int use_utc) {
	static const char* wday_ab[7] = {"Sun","Mon","Tue","Wed","Thu","Fri","Sat"};
	static const char* wday_full[7] = {"Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"};
	static const char* mon_ab[12] = {"Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"};
	static const char* mon_full[12] = {"January","February","March","April","May","June","July","August","September","October","November","December"};
	struct tm tm = *tmv;
	(void)tm_mut;
	long off = 0;
	if(!use_utc) {
		struct tm copy = tm;
		time_t local_as_utc = timegm(&copy);
		off = (long)(local_as_utc - t);
	}
	const char* tzname_str = "UTC";
	char tzbuf[32];
	if(!use_utc && off != 0) {
		const char* tz = getenv("TZ");
		if(tz && isalpha((unsigned char)tz[0])) {
			size_t n = 0;
			while(isalpha((unsigned char)tz[n]) && n + 1 < sizeof(tzbuf)) { tzbuf[n] = tz[n]; n++; }
			tzbuf[n] = 0;
			if(n > 0) tzname_str = tzbuf;
		}
	}
	const char* p = fmt;
	while(*p) {
		if(*p != '%') { ct_buf_addc(b, *p++); continue; }
		p++;
		if(*p == 0) { ct_buf_addc(b, '%'); break; }
		if(*p == ':' && p[1] == 'z') {
			long abs_off = off < 0 ? -off : off;
			char sign = off < 0 ? '-' : '+';
			char tmp[64];
			snprintf(tmp, sizeof(tmp), "%c%02ld:%02ld", sign, abs_off / 3600, (abs_off % 3600) / 60);
			append_str(b, tmp);
			p += 2;
			continue;
		}
		char c = *p++;
		switch(c) {
			case 'a': append_str(b, wday_ab[tm.tm_wday < 0 || tm.tm_wday > 6 ? 0 : tm.tm_wday]); break;
			case 'A': append_str(b, wday_full[tm.tm_wday < 0 || tm.tm_wday > 6 ? 0 : tm.tm_wday]); break;
			case 'b': case 'h': append_str(b, mon_ab[tm.tm_mon < 0 || tm.tm_mon > 11 ? 0 : tm.tm_mon]); break;
			case 'B': append_str(b, mon_full[tm.tm_mon < 0 || tm.tm_mon > 11 ? 0 : tm.tm_mon]); break;
			case 'd': append_num(b, tm.tm_mday, 2, '0'); break;
			case 'e': append_num(b, tm.tm_mday, 2, ' '); break;
			case 'H': append_num(b, tm.tm_hour, 2, '0'); break;
			case 'k': append_num(b, tm.tm_hour, 2, ' '); break;
			case 'I': { int h = tm.tm_hour % 12; if(h == 0) h = 12; append_num(b, h, 2, '0'); break; }
			case 'l': { int h = tm.tm_hour % 12; if(h == 0) h = 12; append_num(b, h, 2, ' '); break; }
			case 'M': append_num(b, tm.tm_min, 2, '0'); break;
			case 'S': append_num(b, tm.tm_sec, 2, '0'); break;
			case 'p': append_str(b, tm.tm_hour < 12 ? "AM" : "PM"); break;
			case 'P': append_str(b, tm.tm_hour < 12 ? "am" : "pm"); break;
			case 'j': append_num(b, tm.tm_yday + 1, 3, '0'); break;
			case 'u': append_num(b, tm.tm_wday == 0 ? 7 : tm.tm_wday, 1, '0'); break;
			case 'w': append_num(b, tm.tm_wday, 1, '0'); break;
			case 'm': append_num(b, tm.tm_mon + 1, 2, '0'); break;
			case 'y': append_num(b, (tm.tm_year + 1900) % 100, 2, '0'); break;
			case 'Y': append_num(b, tm.tm_year + 1900, 4, '0'); break;
			case 'C': append_num(b, (tm.tm_year + 1900) / 100, 2, '0'); break;
			case 's': {
				char tmp[32]; snprintf(tmp, sizeof(tmp), "%lld", (long long)t); append_str(b, tmp); break;
			}
			case 'N': {
				char tmp[32]; snprintf(tmp, sizeof(tmp), "%09ld", nsec); append_str(b, tmp); break;
			}
			case 'z': {
				long abs_off = off < 0 ? -off : off;
				char sign = off < 0 ? '-' : '+';
				char tmp[64];
				snprintf(tmp, sizeof(tmp), "%c%02ld%02ld", sign, abs_off / 3600, (abs_off % 3600) / 60);
				append_str(b, tmp);
				break;
			}
			case 'Z': append_str(b, tzname_str); break;
			case 'F': format_date(b, "%Y-%m-%d", &tm, &tm, t, nsec, use_utc); break;
			case 'T': format_date(b, "%H:%M:%S", &tm, &tm, t, nsec, use_utc); break;
			case 'R': format_date(b, "%H:%M", &tm, &tm, t, nsec, use_utc); break;
			case 'D': format_date(b, "%m/%d/%y", &tm, &tm, t, nsec, use_utc); break;
			case 'X': format_date(b, "%H:%M:%S", &tm, &tm, t, nsec, use_utc); break;
			case 'x': format_date(b, "%m/%d/%y", &tm, &tm, t, nsec, use_utc); break;
			case 'c': format_date(b, "%a %b %e %H:%M:%S %Y", &tm, &tm, t, nsec, use_utc); break;
			case 'n': ct_buf_addc(b, '\n'); break;
			case 't': ct_buf_addc(b, '\t'); break;
			case '%': ct_buf_addc(b, '%'); break;
			default:
				ct_buf_addc(b, '%');
				ct_buf_addc(b, c);
				break;
		}
	}
}

static const char* iso_format(const char* f) {
	if(f == NULL || strcmp(f, "date") == 0) return "%Y-%m-%d";
	if(strcmp(f, "hours") == 0) return "%Y-%m-%dT%H%:z";
	if(strcmp(f, "minutes") == 0) return "%Y-%m-%dT%H:%M%:z";
	if(strcmp(f, "seconds") == 0) return "%Y-%m-%dT%H:%M:%S%:z";
	if(strcmp(f, "ns") == 0) return "%Y-%m-%dT%H:%M:%S.%N%:z";
	return NULL;
}

static const char* rfc3339_format(const char* f) {
	if(strcmp(f, "date") == 0) return "%Y-%m-%d";
	if(strcmp(f, "seconds") == 0) return "%Y-%m-%d %H:%M:%S%:z";
	if(strcmp(f, "ns") == 0) return "%Y-%m-%d %H:%M:%S.%N%:z";
	return NULL;
}

int main(int argc, char** argv) {
	int use_utc = 0, rfc_email = 0;
	const char* date_str = NULL;
	const char* ref_file = NULL;
	const char* set_str = NULL;
	const char* user_fmt = NULL;
	const char* iso_fmt = NULL;
	const char* rfc_fmt = NULL;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("date (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) {
				if(argv[i][0] == '+') user_fmt = argv[i] + 1;
				else { fprintf(stderr, "%s: extra operand '%s'\n", prog, argv[i]); return 2; }
			}
			break;
		}
		if(strcmp(a, "-u") == 0 || strcmp(a, "--utc") == 0 || strcmp(a, "--universal") == 0) { use_utc = 1; continue; }
		if(strcmp(a, "-R") == 0 || strcmp(a, "--rfc-email") == 0) { rfc_email = 1; continue; }
		if(strcmp(a, "--iso-8601") == 0 || strcmp(a, "-I") == 0) { iso_fmt = "date"; continue; }
		if(strncmp(a, "--iso-8601=", 11) == 0) {
			iso_fmt = a + 11;
			if(iso_format(iso_fmt) == NULL) { fprintf(stderr, "%s: invalid argument '%s' for '--iso-8601'\n", prog, iso_fmt); return 1; }
			continue;
		}
		if(strncmp(a, "-I", 2) == 0 && a[2] != 0) {
			iso_fmt = a + 2;
			if(iso_format(iso_fmt) == NULL) { fprintf(stderr, "%s: invalid argument '%s' for '-I'\n", prog, iso_fmt); return 1; }
			continue;
		}
		if(strncmp(a, "--rfc-3339=", 11) == 0) {
			rfc_fmt = a + 11;
			if(rfc3339_format(rfc_fmt) == NULL) { fprintf(stderr, "%s: invalid argument '%s' for '--rfc-3339'\n", prog, rfc_fmt); return 1; }
			continue;
		}
		if(strcmp(a, "-d") == 0 || strcmp(a, "--date") == 0) {
			if(++i >= argc) { fprintf(stderr, "%s: option '%s' requires an argument\n", prog, a); return 1; }
			date_str = argv[i];
			continue;
		}
		if(strncmp(a, "--date=", 7) == 0) { date_str = a + 7; continue; }
		if(strncmp(a, "-d", 2) == 0 && a[2] != 0) { date_str = a + 2; continue; }
		if(strcmp(a, "-r") == 0 || strcmp(a, "--reference") == 0) {
			if(++i >= argc) { fprintf(stderr, "%s: option '%s' requires an argument\n", prog, a); return 1; }
			ref_file = argv[i];
			continue;
		}
		if(strncmp(a, "--reference=", 12) == 0) { ref_file = a + 12; continue; }
		if(strncmp(a, "-r", 2) == 0 && a[2] != 0) { ref_file = a + 2; continue; }
		if(strcmp(a, "-s") == 0 || strcmp(a, "--set") == 0) {
			if(++i >= argc) { fprintf(stderr, "%s: option '%s' requires an argument\n", prog, a); return 1; }
			set_str = argv[i];
			continue;
		}
		if(strncmp(a, "--set=", 6) == 0) { set_str = a + 6; continue; }
		if(strncmp(a, "-s", 2) == 0 && a[2] != 0) { set_str = a + 2; continue; }
		if(a[0] == '+' && a[1] != 0) { user_fmt = a + 1; continue; }
		fprintf(stderr, "%s: extra operand '%s'\n", prog, a);
		return 2;
	}
	time_t t = 0;
	long nsec = 0;
	int have_time = 0;
	if(set_str != NULL) {
		if(parse_date_string(set_str, use_utc, &t, &nsec) != 0) {
			fprintf(stderr, "%s: invalid date '%s'\n", prog, set_str);
			return 1;
		}
		struct timespec ts;
		ts.tv_sec = t;
		ts.tv_nsec = nsec;
		if(clock_settime(CLOCK_REALTIME, &ts) != 0) {
			fprintf(stderr, "%s: cannot set date: %s\n", prog, strerror(errno));
			return 1;
		}
		have_time = 1;
	}
	else if(date_str != NULL) {
		if(parse_date_string(date_str, use_utc, &t, &nsec) != 0) {
			fprintf(stderr, "%s: invalid date '%s'\n", prog, date_str);
			return 1;
		}
		have_time = 1;
	}
	else if(ref_file != NULL) {
		struct stat st;
		if(stat(ref_file, &st) != 0) {
			fprintf(stderr, "%s: %s: %s\n", prog, ref_file, strerror(errno));
			return 1;
		}
		t = st.st_mtime;
		nsec = 0;
		have_time = 1;
	}
	if(!have_time) {
		struct timespec ts;
		if(clock_gettime(CLOCK_REALTIME, &ts) == 0) {
			t = ts.tv_sec;
			nsec = ts.tv_nsec;
		}
		else t = time(NULL);
	}
	const char* fmt;
	if(user_fmt != NULL) fmt = user_fmt;
	else if(iso_fmt != NULL) fmt = iso_format(iso_fmt);
	else if(rfc_fmt != NULL) fmt = rfc3339_format(rfc_fmt);
	else if(rfc_email) fmt = "%a, %d %b %Y %H:%M:%S %z";
	else fmt = "%a %b %e %H:%M:%S %Z %Y";
	struct tm tmbuf;
	struct tm* tm = use_utc ? gmtime_r(&t, &tmbuf) : localtime_r(&t, &tmbuf);
	if(tm == NULL) {
		fprintf(stderr, "%s: time conversion failed\n", prog);
		return 1;
	}
	CtBuf out;
	ct_buf_init(&out);
	format_date(&out, fmt, tm, tm, t, nsec, use_utc);
	printf("%s\n", out.data);
	ct_buf_free(&out);
	return 0;
}
