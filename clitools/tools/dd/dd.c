/* dd - convert and copy a file.
   Supports if= of= bs= ibs= obs= count= skip= seek= conv= iflag= oflag= status=. */
#include <clitools.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <ctype.h>

static const char* prog = "dd";

static void usage(FILE* out) {
	fprintf(out, "Usage: dd [OPERAND]...\n");
	fprintf(out, "Copy a file, converting and formatting according to the operands.\n");
	fprintf(out, "  if=FILE      read from FILE instead of stdin\n");
	fprintf(out, "  of=FILE      write to FILE instead of stdout\n");
	fprintf(out, "  bs=BYTES     read and write BYTES bytes at a time\n");
	fprintf(out, "  ibs=BYTES    read BYTES bytes at a time\n");
	fprintf(out, "  obs=BYTES    write BYTES bytes at a time\n");
	fprintf(out, "  count=N      copy only N input blocks (or bytes with iflag=count_bytes)\n");
	fprintf(out, "  skip=N       skip N input blocks (or bytes with iflag=skip_bytes)\n");
	fprintf(out, "  seek=N       skip N output blocks (or bytes with oflag=seek_bytes)\n");
	fprintf(out, "  conv=CONVS   notrunc,noerror,sync,ucase,lcase,swab,excl,fsync,fdatasync,append\n");
	fprintf(out, "  iflag=FLAGS  count_bytes,skip_bytes,fullblock\n");
	fprintf(out, "  oflag=FLAGS  seek_bytes,append,direct\n");
	fprintf(out, "  status=LEVEL none,noxfer,progress\n");
	fprintf(out, "  --help / --version\n");
}

static int parse_num(const char* s, unsigned long long* out) {
	while(isspace((unsigned char)*s)) s++;
	if(!isdigit((unsigned char)*s)) return -1;
	char* endp;
	errno = 0;
	unsigned long long v = strtoull(s, &endp, 10);
	if(endp == s) return -1;
	unsigned long long mult = 1;
	if(*endp) {
		if(strcmp(endp, "c") == 0) mult = 1;
		else if(strcmp(endp, "w") == 0) mult = 2;
		else if(strcmp(endp, "b") == 0) mult = 512;
		else if(strcmp(endp, "k") == 0 || strcmp(endp, "K") == 0 || strcmp(endp, "KiB") == 0) mult = 1024ULL;
		else if(strcmp(endp, "KB") == 0 || strcmp(endp, "kB") == 0) mult = 1000ULL;
		else if(strcmp(endp, "M") == 0 || strcmp(endp, "MiB") == 0) mult = 1024ULL * 1024ULL;
		else if(strcmp(endp, "MB") == 0) mult = 1000000ULL;
		else if(strcmp(endp, "G") == 0 || strcmp(endp, "GiB") == 0) mult = 1024ULL * 1024ULL * 1024ULL;
		else if(strcmp(endp, "GB") == 0) mult = 1000000000ULL;
		else if(strcmp(endp, "T") == 0 || strcmp(endp, "TiB") == 0) mult = 1024ULL * 1024ULL * 1024ULL * 1024ULL;
		else if(strcmp(endp, "TB") == 0) mult = 1000000000000ULL;
		else return -1;
	}
	*out = v * mult;
	return 0;
}

typedef struct {
	const char* if_path;
	const char* of_path;
	unsigned long long ibs, obs;
	int has_count, has_skip, has_seek;
	unsigned long long count, skip, seek;
	int conv_notrunc, conv_noerror, conv_sync, conv_ucase, conv_lcase;
	int conv_swab, conv_excl, conv_fsync, conv_fdatasync, conv_append;
	int iflag_count_bytes, iflag_skip_bytes;
	int oflag_seek_bytes, oflag_append;
	int status_none, status_noxfer;
} DdOpts;

static int parse_conv(DdOpts* o, const char* s) {
	char* copy = ct_xstrdup(s);
	char* p = copy;
	while(p && *p) {
		char* comma = strchr(p, ',');
		if(comma) *comma = 0;
		if(strcmp(p, "notrunc") == 0) o->conv_notrunc = 1;
		else if(strcmp(p, "noerror") == 0) o->conv_noerror = 1;
		else if(strcmp(p, "sync") == 0) o->conv_sync = 1;
		else if(strcmp(p, "ucase") == 0) o->conv_ucase = 1;
		else if(strcmp(p, "lcase") == 0) o->conv_lcase = 1;
		else if(strcmp(p, "swab") == 0) o->conv_swab = 1;
		else if(strcmp(p, "excl") == 0) o->conv_excl = 1;
		else if(strcmp(p, "fsync") == 0) o->conv_fsync = 1;
		else if(strcmp(p, "fdatasync") == 0) o->conv_fdatasync = 1;
		else if(strcmp(p, "append") == 0) o->conv_append = 1;
		else { fprintf(stderr, "%s: invalid conversion '%s'\n", prog, p); free(copy); return -1; }
		if(!comma) break;
		p = comma + 1;
	}
	free(copy);
	return 0;
}

static int parse_iflag(DdOpts* o, const char* s) {
	char* copy = ct_xstrdup(s);
	char* p = copy;
	while(p && *p) {
		char* comma = strchr(p, ',');
		if(comma) *comma = 0;
		if(strcmp(p, "count_bytes") == 0) o->iflag_count_bytes = 1;
		else if(strcmp(p, "skip_bytes") == 0) o->iflag_skip_bytes = 1;
		else if(strcmp(p, "fullblock") == 0) { /* always full block */ }
		else if(strcmp(p, "direct") == 0) { /* ignore */ }
		else { fprintf(stderr, "%s: invalid input flag '%s'\n", prog, p); free(copy); return -1; }
		if(!comma) break;
		p = comma + 1;
	}
	free(copy);
	return 0;
}

static int parse_oflag(DdOpts* o, const char* s) {
	char* copy = ct_xstrdup(s);
	char* p = copy;
	while(p && *p) {
		char* comma = strchr(p, ',');
		if(comma) *comma = 0;
		if(strcmp(p, "seek_bytes") == 0) o->oflag_seek_bytes = 1;
		else if(strcmp(p, "append") == 0) o->oflag_append = 1;
		else if(strcmp(p, "direct") == 0) { /* ignore */ }
		else { fprintf(stderr, "%s: invalid output flag '%s'\n", prog, p); free(copy); return -1; }
		if(!comma) break;
		p = comma + 1;
	}
	free(copy);
	return 0;
}

static int write_all(int fd, const unsigned char* buf, size_t len) {
	size_t off = 0;
	while(off < len) {
		ssize_t w = write(fd, buf + off, len - off);
		if(w < 0) {
			if(errno == EINTR) continue;
			return -1;
		}
		if(w == 0) { errno = EIO; return -1; }
		off += (size_t)w;
	}
	return 0;
}

static ssize_t discard_bytes(int fd, unsigned long long bytes, unsigned char* buf, size_t bufsz) {
	unsigned long long left = bytes;
	while(left > 0) {
		size_t want = left > bufsz ? bufsz : (size_t)left;
		ssize_t n = read(fd, buf, want);
		if(n < 0) {
			if(errno == EINTR) continue;
			return -1;
		}
		if(n == 0) break;
		left -= (unsigned long long)n;
	}
	return 0;
}

int main(int argc, char** argv) {
	DdOpts o;
	memset(&o, 0, sizeof(o));
	o.ibs = 512;
	o.obs = 512;
	int i;
	for(i = 1; i < argc; i++) {
		const char* a = argv[i];
		if(strcmp(a, "--help") == 0) { usage(stdout); return 0; }
		if(strcmp(a, "--version") == 0) { printf("dd (EwokOS clitools) 1.0\n"); return 0; }
		if(strcmp(a, "--") == 0) continue;
		const char* eq = strchr(a, '=');
		if(eq == NULL) {
			fprintf(stderr, "%s: unrecognized operand '%s'\n", prog, a);
			return 1;
		}
		size_t klen = (size_t)(eq - a);
		const char* key = a;
		const char* val = eq + 1;
		if(klen == 2 && strncmp(key, "if", 2) == 0) o.if_path = val;
		else if(klen == 2 && strncmp(key, "of", 2) == 0) o.of_path = val;
		else if(klen == 2 && strncmp(key, "bs", 2) == 0) {
			unsigned long long v;
			if(parse_num(val, &v) != 0 || v == 0) { fprintf(stderr, "%s: invalid number '%s'\n", prog, val); return 1; }
			o.ibs = o.obs = v;
		}
		else if(klen == 3 && strncmp(key, "ibs", 3) == 0) {
			unsigned long long v;
			if(parse_num(val, &v) != 0 || v == 0) { fprintf(stderr, "%s: invalid number '%s'\n", prog, val); return 1; }
			o.ibs = v;
		}
		else if(klen == 3 && strncmp(key, "obs", 3) == 0) {
			unsigned long long v;
			if(parse_num(val, &v) != 0 || v == 0) { fprintf(stderr, "%s: invalid number '%s'\n", prog, val); return 1; }
			o.obs = v;
		}
		else if(klen == 5 && strncmp(key, "count", 5) == 0) {
			if(parse_num(val, &o.count) != 0) { fprintf(stderr, "%s: invalid number '%s'\n", prog, val); return 1; }
			o.has_count = 1;
		}
		else if(klen == 4 && strncmp(key, "skip", 4) == 0) {
			if(parse_num(val, &o.skip) != 0) { fprintf(stderr, "%s: invalid number '%s'\n", prog, val); return 1; }
			o.has_skip = 1;
		}
		else if(klen == 4 && strncmp(key, "seek", 4) == 0) {
			if(parse_num(val, &o.seek) != 0) { fprintf(stderr, "%s: invalid number '%s'\n", prog, val); return 1; }
			o.has_seek = 1;
		}
		else if(klen == 4 && strncmp(key, "conv", 4) == 0) {
			if(parse_conv(&o, val) != 0) return 1;
		}
		else if(klen == 5 && strncmp(key, "iflag", 5) == 0) {
			if(parse_iflag(&o, val) != 0) return 1;
		}
		else if(klen == 5 && strncmp(key, "oflag", 5) == 0) {
			if(parse_oflag(&o, val) != 0) return 1;
		}
		else if(klen == 6 && strncmp(key, "status", 6) == 0) {
			if(strcmp(val, "none") == 0) o.status_none = 1;
			else if(strcmp(val, "noxfer") == 0) o.status_noxfer = 1;
			else if(strcmp(val, "progress") == 0) { /* accepted */ }
			else { fprintf(stderr, "%s: invalid status level '%s'\n", prog, val); return 1; }
		}
		else {
			fprintf(stderr, "%s: unrecognized operand '%s'\n", prog, a);
			return 1;
		}
	}
	if(o.ibs > (1ULL << 30) || o.obs > (1ULL << 30)) {
		fprintf(stderr, "%s: block size too large\n", prog);
		return 1;
	}
	int in_fd = 0, out_fd = 1;
	if(o.if_path && strcmp(o.if_path, "-") != 0) {
		in_fd = open(o.if_path, O_RDONLY);
		if(in_fd < 0) {
			fprintf(stderr, "%s: failed to open '%s': %s\n", prog, o.if_path, strerror(errno));
			return 1;
		}
	}
	if(o.of_path && strcmp(o.of_path, "-") != 0) {
		int flags = O_WRONLY | O_CREAT;
		if(o.conv_excl) flags |= O_EXCL;
		if(o.conv_append || o.oflag_append) flags |= O_APPEND;
		if(!o.conv_notrunc && !(o.conv_append || o.oflag_append)) flags |= O_TRUNC;
		out_fd = open(o.of_path, flags, 0666);
		if(out_fd < 0) {
			fprintf(stderr, "%s: failed to open '%s': %s\n", prog, o.of_path, strerror(errno));
			if(in_fd > 0) close(in_fd);
			return 1;
		}
	}
	size_t bufsz = (size_t)(o.ibs > o.obs ? o.ibs : o.obs);
	unsigned char* ibuf = (unsigned char*)ct_xmalloc(bufsz);
	unsigned long long skip_bytes = o.skip * (o.iflag_skip_bytes ? 1ULL : o.ibs);
	if(o.has_skip && skip_bytes > 0) {
		if(discard_bytes(in_fd, skip_bytes, ibuf, bufsz) != 0) {
			fprintf(stderr, "%s: error skipping input: %s\n", prog, strerror(errno));
			free(ibuf);
			return 1;
		}
	}
	unsigned long long seek_off = o.seek * (o.oflag_seek_bytes ? 1ULL : o.obs);
	if(o.has_seek && seek_off > 0 && !o.conv_append && !o.oflag_append) {
		if(lseek(out_fd, (off_t)seek_off, SEEK_SET) == (off_t)-1) {
			fprintf(stderr, "%s: cannot seek on output: %s\n", prog, strerror(errno));
			free(ibuf);
			return 1;
		}
	}
	unsigned long long in_full = 0, in_partial = 0;
	unsigned long long out_full = 0, out_partial = 0;
	unsigned long long copied = 0;
	unsigned long long bytes_read = 0;
	unsigned long long blocks_done = 0;
	int status = 0;
	for(;;) {
		size_t want = (size_t)o.ibs;
		if(o.has_count) {
			if(o.iflag_count_bytes) {
				if(bytes_read >= o.count) break;
				unsigned long long rem = o.count - bytes_read;
				if(rem < (unsigned long long)want) want = (size_t)rem;
			}
			else if(blocks_done >= o.count) break;
		}
		size_t got = 0;
		int read_err = 0;
		while(got < want) {
			ssize_t n = read(in_fd, ibuf + got, want - got);
			if(n < 0) {
				if(errno == EINTR) continue;
				read_err = 1;
				break;
			}
			if(n == 0) break;
			got += (size_t)n;
		}
		if(read_err) {
			fprintf(stderr, "%s: error reading input: %s\n", prog, strerror(errno));
			status = 1;
			break;
		}
		if(got == 0) break;
		bytes_read += got;
		blocks_done++;
		if(o.conv_ucase || o.conv_lcase || o.conv_swab) {
			size_t j;
			if(o.conv_ucase) {
				for(j = 0; j < got; j++) ibuf[j] = (unsigned char)toupper(ibuf[j]);
			}
			if(o.conv_lcase) {
				for(j = 0; j < got; j++) ibuf[j] = (unsigned char)tolower(ibuf[j]);
			}
			if(o.conv_swab) {
				for(j = 0; j + 1 < got; j += 2) {
					unsigned char t = ibuf[j];
					ibuf[j] = ibuf[j + 1];
					ibuf[j + 1] = t;
				}
			}
		}
		size_t out_len = got;
		if(o.conv_sync && got < (size_t)o.ibs) {
			memset(ibuf + got, 0, (size_t)o.ibs - got);
			out_len = (size_t)o.ibs;
		}
		if(got == (size_t)o.ibs) in_full++; else in_partial++;
		if(write_all(out_fd, ibuf, out_len) != 0) {
			fprintf(stderr, "%s: error writing output: %s\n", prog, strerror(errno));
			status = 1;
			break;
		}
		copied += out_len;
	}
	if(out_fd >= 0 && out_fd != 1) {
		if(o.conv_fsync) fsync(out_fd);
		if(o.conv_fdatasync) fdatasync(out_fd);
		close(out_fd);
	}
	if(in_fd > 0) close(in_fd);
	free(ibuf);
	if(o.obs > 0) {
		out_full = copied / o.obs;
		out_partial = (copied % o.obs) ? 1 : 0;
	}
	if(!o.status_none) {
		fprintf(stderr, "%llu+%llu records in\n", in_full, in_partial);
		fprintf(stderr, "%llu+%llu records out\n", out_full, out_partial);
		if(!o.status_noxfer) {
			fprintf(stderr, "%llu bytes copied\n", copied);
		}
	}
	return status;
}
