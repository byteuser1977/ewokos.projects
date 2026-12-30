/* touch - change file timestamps / create empty files.
   Supports -a -m -c -d DATE -t STAMP -r FILE --time=WORD. */
#include <clitools.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#if !defined(__ewokos__)
#include <utime.h>
#endif
#include <ctype.h>

static const char* prog = "touch";

static void usage(FILE* out) {
	fprintf(out, "Usage: touch [OPTION]... FILE...\n");
	fprintf(out, "Update the access and modification times of each FILE to the current time.\n");
	fprintf(out, "  -a                     change only the access time\n");
	fprintf(out, "  -m                     change only the modification time\n");
	fprintf(out, "  -c, --no-create        do not create any files\n");
	fprintf(out, "  -d, --date=STRING      use STRING instead of current time\n");
	fprintf(out, "  -t STAMP               use [[CC]YY]MMDDhhmm[.ss] instead of current time\n");
	fprintf(out, "  -r, --reference=FILE   use this file's times instead of current time\n");
	fprintf(out, "      --time=WORD        atime/access/use or mtime/modify\n");
	fprintf(out, "  -h, --no-dereference   affect symbolic links instead (no-op)\n");
	fprintf(out, "      --help / --version\n");
}

static int read_uint_field(const char** pp, int min_digits, int max_digits, int* out) {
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

static int parse_iso_date(const char* s, time_t* out) {
	while(isspace((unsigned char)*s)) s++;
	if(*s == '@') {
		char* endp;
		double d = strtod(s + 1, &endp);
		if(endp == s + 1) return -1;
		*out = (time_t)d;
		return 0;
	}
	int Y = 0, M = 0, D = 0, h = 0, mi = 0, sec = 0;
	if(read_uint_field(&s, 4, 4, &Y) != 0) {
		/* also try MM/DD/YYYY */
		if(read_uint_field(&s, 1, 2, &M) != 0 || *s != '/') return -1;
		s++;
		if(read_uint_field(&s, 1, 2, &D) != 0 || *s != '/') return -1;
		s++;
		if(read_uint_field(&s, 4, 4, &Y) != 0) return -1;
	}
	else {
		if(*s != '-' && *s != '/') return -1;
		s++;
		if(read_uint_field(&s, 1, 2, &M) != 0) return -1;
		if(*s != '-' && *s != '/') return -1;
		s++;
		if(read_uint_field(&s, 1, 2, &D) != 0) return -1;
	}
	if(*s == 'T' || *s == ' ' || *s == 't' || *s == ':') {
		if(*s == ':' && Y > 0) {
			/* unusual; ignore */
		}
		else s++;
		if(read_uint_field(&s, 1, 2, &h) != 0 || *s != ':') return -1;
		s++;
		if(read_uint_field(&s, 1, 2, &mi) != 0) return -1;
		if(*s == ':') {
			s++;
			if(read_uint_field(&s, 1, 2, &sec) != 0) return -1;
		}
	}
	struct tm tm;
	memset(&tm, 0, sizeof(tm));
	tm.tm_year = Y - 1900;
	tm.tm_mon = M - 1;
	tm.tm_mday = D;
	tm.tm_hour = h;
	tm.tm_min = mi;
	tm.tm_sec = sec;
	tm.tm_isdst = -1;
	time_t t = mktime(&tm);
	if(t == (time_t)-1) return -1;
	*out = t;
	return 0;
}

static int parse_t_stamp(const char* s, time_t* out) {
	char digits[32];
	int nd = 0;
	int sec = -1;
	const char* p = s;
	while(*p && isdigit((unsigned char)*p) && nd < 30) digits[nd++] = *p++;
	if(*p == '.') {
		p++;
		int s1 = 0, s2 = 0;
		if(!isdigit((unsigned char)p[0]) || !isdigit((unsigned char)p[1])) return -1;
		s1 = p[0] - '0'; s2 = p[1] - '0';
		sec = s1 * 10 + s2;
	}
	digits[nd] = 0;
	if(nd != 8 && nd != 10 && nd != 12) return -1;
	int pos = 0;
	struct tm tm;
	memset(&tm, 0, sizeof(tm));
	time_t now = time(NULL);
	struct tm* lt = localtime(&now);
	int curyear = lt ? lt->tm_year + 1900 : 1970;
	int year;
	if(nd == 12) {
		year = (digits[0]-'0')*1000 + (digits[1]-'0')*100 + (digits[2]-'0')*10 + (digits[3]-'0');
		pos = 4;
	}
	else if(nd == 10) {
		int yy = (digits[0]-'0')*10 + (digits[1]-'0');
		year = yy >= 69 ? 1900 + yy : 2000 + yy;
		pos = 2;
	}
	else {
		year = curyear;
		pos = 0;
	}
	int M = (digits[pos]-'0')*10 + (digits[pos+1]-'0'); pos += 2;
	int D = (digits[pos]-'0')*10 + (digits[pos+1]-'0'); pos += 2;
	int h = (digits[pos]-'0')*10 + (digits[pos+1]-'0'); pos += 2;
	int mi = (digits[pos]-'0')*10 + (digits[pos+1]-'0'); pos += 2;
	int s2 = sec >= 0 ? sec : 0;
	tm.tm_year = year - 1900;
	tm.tm_mon = M - 1;
	tm.tm_mday = D;
	tm.tm_hour = h;
	tm.tm_min = mi;
	tm.tm_sec = s2;
	tm.tm_isdst = -1;
	time_t t = mktime(&tm);
	if(t == (time_t)-1) return -1;
	*out = t;
	return 0;
}

typedef struct {
	int no_create;
	int atime_sel;
	int mtime_sel;
	int has_time;
	time_t t;
	const char* ref;
} TouchOpts;

static int touch_one(const char* path, const TouchOpts* o) {
	struct stat st;
	int exists = (stat(path, &st) == 0);
	int atime_sel = o->atime_sel;
	int mtime_sel = o->mtime_sel;
	if(!atime_sel && !mtime_sel) { atime_sel = 1; mtime_sel = 1; }
	if(!exists) {
		if(o->no_create) return 0;
		int fd = open(path, O_WRONLY | O_CREAT, 0644);
		if(fd < 0) {
			fprintf(stderr, "%s: cannot touch '%s': %s\n", prog, path, strerror(errno));
			return -1;
		}
		close(fd);
		if(!o->has_time && o->ref == NULL) return 0;
		if(stat(path, &st) != 0) {
			time_t now = time(NULL);
			st.st_atime = now;
			st.st_mtime = now;
		}
	}
	int have_ref = 0;
	struct stat rst;
	if(o->ref != NULL) {
		if(stat(o->ref, &rst) != 0) {
			fprintf(stderr, "%s: failed to get attributes of '%s': %s\n", prog, o->ref, strerror(errno));
			return -1;
		}
		have_ref = 1;
	}
	time_t now = time(NULL);
	if(o->has_time || have_ref) {
		time_t ta = have_ref ? rst.st_atime : o->t;
		time_t tm = have_ref ? rst.st_mtime : o->t;
		struct utimbuf tb;
		tb.actime = atime_sel ? ta : st.st_atime;
		tb.modtime = mtime_sel ? tm : st.st_mtime;
		(void)now;
		if(utime(path, &tb) != 0) {
			fprintf(stderr, "%s: setting times of '%s': %s\n", prog, path, strerror(errno));
			return -1;
		}
	}
	else if(atime_sel && mtime_sel) {
		if(utime(path, NULL) != 0) {
			fprintf(stderr, "%s: setting times of '%s': %s\n", prog, path, strerror(errno));
			return -1;
		}
	}
	else {
		struct utimbuf tb;
		tb.actime = atime_sel ? now : st.st_atime;
		tb.modtime = mtime_sel ? now : st.st_mtime;
		if(utime(path, &tb) != 0) {
			fprintf(stderr, "%s: setting times of '%s': %s\n", prog, path, strerror(errno));
			return -1;
		}
	}
	return 0;
}

int main(int argc, char** argv) {
	TouchOpts o;
	memset(&o, 0, sizeof(o));
	const char** files = (const char**)ct_xcalloc((size_t)argc + 1, sizeof(char*));
	int nfiles = 0;
	int i;
	int parse_error = 0;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--") == 0) {
			for(i++; i < argc; i++) files[nfiles++] = argv[i];
			break;
		}
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("touch (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--no-create") == 0) { o.no_create = 1; continue; }
		if(strcmp(a, "--no-dereference") == 0) continue;
		if(strncmp(a, "--date=", 7) == 0) {
			if(parse_iso_date(a + 7, &o.t) != 0) {
				fprintf(stderr, "%s: invalid date format '%s'\n", prog, a + 7);
				parse_error = 1;
			}
			o.has_time = 1;
			continue;
		}
		if(strcmp(a, "--date") == 0 || strcmp(a, "-d") == 0) {
			const char* v;
			if(a[1] == 'd' && a[0] == '-' && a[1] == 'd' && a[2]) { v = a + 2; }
			else { if(++i >= argc) { usage(stderr); return 2; } v = argv[i]; }
			if(parse_iso_date(v, &o.t) != 0) {
				fprintf(stderr, "%s: invalid date format '%s'\n", prog, v);
				parse_error = 1;
			}
			o.has_time = 1;
			continue;
		}
		if(strncmp(a, "--reference=", 12) == 0) { o.ref = a + 12; o.has_time = 0; continue; }
		if(strcmp(a, "--reference") == 0 || strcmp(a, "-r") == 0) {
			if(++i >= argc) { usage(stderr); return 2; }
			o.ref = argv[i];
			o.has_time = 0;
			continue;
		}
		if(strncmp(a, "--time=", 7) == 0) {
			const char* w = a + 7;
			if(strcmp(w, "atime") == 0 || strcmp(w, "access") == 0 || strcmp(w, "use") == 0) o.atime_sel = 1;
			else if(strcmp(w, "mtime") == 0 || strcmp(w, "modify") == 0) o.mtime_sel = 1;
			else { fprintf(stderr, "%s: invalid argument '%s' for --time\n", prog, w); parse_error = 1; }
			continue;
		}
		if(a[0] == '-' && a[1] != 0 && a[1] != '-') {
			const char* p = a + 1;
			while(*p) {
				char c = *p++;
				if(c == 'a') o.atime_sel = 1;
				else if(c == 'm') o.mtime_sel = 1;
				else if(c == 'c') o.no_create = 1;
				else if(c == 'h') { /* no-op */ }
				else if(c == 'd' || c == 't' || c == 'r') {
					const char* v;
					if(*p) { v = p; p += strlen(p); }
					else { if(++i >= argc) { usage(stderr); return 2; } v = argv[i]; }
					if(c == 'd') {
						if(parse_iso_date(v, &o.t) != 0) {
							fprintf(stderr, "%s: invalid date format '%s'\n", prog, v);
							parse_error = 1;
						}
						o.has_time = 1;
						o.ref = NULL;
					}
					else if(c == 't') {
						if(parse_t_stamp(v, &o.t) != 0) {
							fprintf(stderr, "%s: invalid date format '%s'\n", prog, v);
							parse_error = 1;
						}
						o.has_time = 1;
						o.ref = NULL;
					}
					else { o.ref = v; o.has_time = 0; }
					break;
				}
				else { fprintf(stderr, "%s: invalid option -- '%c'\n", prog, c); usage(stderr); return 2; }
			}
			continue;
		}
		files[nfiles++] = a;
	}
	if(parse_error) { free(files); return 1; }
	if(nfiles == 0) { usage(stderr); free(files); return 2; }
	int status = 0;
	for(i = 0; i < nfiles; i++) {
		if(touch_one(files[i], &o) != 0) status = 1;
	}
	free(files);
	return status;
}
