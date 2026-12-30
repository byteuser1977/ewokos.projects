/* Shared zlib helpers for clitools (linked with -lz). */
#ifndef CT_ZLIB_H
#define CT_ZLIB_H
#include <clitools.h>
#include <zlib.h>

/* Raw/stream compression into memory. window_bits: -15 raw DEFLATE,
   15 zlib wrapper, 31 gzip wrapper. Returns 0 on success, -1 on error. */
static inline int ct_z_deflate_buf(const unsigned char* in, size_t inlen,
		unsigned char** out, size_t* outlen, int window_bits, int level) {
	z_stream s;
	memset(&s, 0, sizeof(s));
	int rc = deflateInit2(&s, level, Z_DEFLATED, window_bits, 8, Z_DEFAULT_STRATEGY);
	if(rc != Z_OK) return -1;
	uLong bound = deflateBound(&s, (uLong)inlen) + 128;
	if(bound < 128) bound = 128;
	unsigned char* buf = (unsigned char*)ct_xmalloc((size_t)bound);
	s.next_in = (Bytef*)(in ? in : (const unsigned char*)"");
	s.avail_in = (uInt)inlen;
	size_t cap = (size_t)bound;
	size_t total = 0;
	for(;;) {
		s.next_out = buf + total;
		s.avail_out = (uInt)(cap - total);
		rc = deflate(&s, Z_FINISH);
		total = cap - s.avail_out;
		if(rc == Z_STREAM_END) break;
		if(rc == Z_OK) {
			if(s.avail_out == 0) {
				cap *= 2;
				buf = (unsigned char*)ct_xrealloc(buf, cap);
				continue;
			}
			continue;
		}
		deflateEnd(&s);
		free(buf);
		return -1;
	}
	deflateEnd(&s);
	*out = buf;
	*outlen = total;
	return 0;
}

/* Inflate stream or raw DEFLATE from memory. Returns 0 on success. */
static inline int ct_z_inflate_buf(const unsigned char* in, size_t inlen,
		unsigned char** out, size_t* outlen, int window_bits) {
	z_stream s;
	memset(&s, 0, sizeof(s));
	int rc = inflateInit2(&s, window_bits);
	if(rc != Z_OK) return -1;
	s.next_in = (Bytef*)(in ? in : (const unsigned char*)"");
	s.avail_in = (uInt)inlen;
	size_t cap = inlen * 4 + 1024;
	if(cap < 1024) cap = 1024;
	unsigned char* buf = (unsigned char*)ct_xmalloc(cap);
	size_t total = 0;
	rc = Z_OK;
	for(;;) {
		if(total == cap) {
			cap *= 2;
			buf = (unsigned char*)ct_xrealloc(buf, cap);
		}
		s.next_out = buf + total;
		s.avail_out = (uInt)(cap - total);
		rc = inflate(&s, Z_NO_FLUSH);
		total = cap - s.avail_out;
		if(rc == Z_STREAM_END) break;
		if(rc == Z_OK) {
			if(s.avail_out == 0) continue;
			if(s.avail_in == 0) { /* truncated */ rc = Z_BUF_ERROR; break; }
			continue;
		}
		if(rc == Z_BUF_ERROR && s.avail_out == 0) continue;
		break;
	}
	inflateEnd(&s);
	if(rc != Z_STREAM_END) {
		free(buf);
		return -1;
	}
	*out = buf;
	*outlen = total;
	return 0;
}

/* Stream compress FILE* in to FILE* out. window_bits as above.
   If gzip_name/mtime given (or window_bits has gzip wrapper), set gzip header. */
static inline int ct_z_deflate_stream(FILE* in, FILE* out, int window_bits, int level,
		const char* gzip_name, unsigned long mtime) {
	z_stream s;
	memset(&s, 0, sizeof(s));
	int rc = deflateInit2(&s, level, Z_DEFLATED, window_bits, 8, Z_DEFAULT_STRATEGY);
	if(rc != Z_OK) return -1;
	gz_header hdr;
	int set_hdr = 0;
	if((window_bits & 0x1f) == 0x1f) {
		memset(&hdr, 0, sizeof(hdr));
		hdr.time = mtime;
		hdr.os = 3; /* Unix */
		if(gzip_name && gzip_name[0]) {
			hdr.name = (Bytef*)gzip_name;
			set_hdr = 1;
		}
		if(set_hdr || mtime) {
			deflateSetHeader(&s, &hdr);
		}
	}
	unsigned char inbuf[65536];
	unsigned char outbuf[65536];
	int ret = 0;
	for(;;) {
		size_t n = fread(inbuf, 1, sizeof(inbuf), in);
		if(ferror(in)) { ret = -1; break; }
		s.next_in = inbuf;
		s.avail_in = (uInt)n;
		int flush = feof(in) ? Z_FINISH : Z_NO_FLUSH;
		do {
			s.next_out = outbuf;
			s.avail_out = sizeof(outbuf);
			rc = deflate(&s, flush);
			if(rc == Z_STREAM_ERROR) { ret = -1; break; }
			size_t have = sizeof(outbuf) - s.avail_out;
			if(have > 0 && fwrite(outbuf, 1, have, out) != have) { ret = -1; break; }
		} while(s.avail_out == 0);
		if(ret != 0) break;
		if(flush == Z_FINISH) break;
	}
	deflateEnd(&s);
	return ret;
}

/* Stream inflate FILE* in to FILE* out.
   window_bits 31 = gzip; 15 = zlib; 15+32 = auto gzip/zlib.
   If multiple != 0, concatenated streams (e.g. multi-member gzip) are processed. */
static inline int ct_z_inflate_stream(FILE* in, FILE* out, int window_bits, int multiple) {
	z_stream s;
	memset(&s, 0, sizeof(s));
	int rc = inflateInit2(&s, window_bits);
	if(rc != Z_OK) return -1;
	unsigned char inbuf[65536];
	unsigned char outbuf[65536];
	int ret = 0;
	int have_input = 0;
	int eof = 0;
	s.next_in = Z_NULL;
	s.avail_in = 0;
	for(;;) {
		for(;;) {
			if(s.avail_in == 0 && !eof) {
				size_t n = fread(inbuf, 1, sizeof(inbuf), in);
				if(ferror(in)) { ret = -1; break; }
				if(n == 0) { eof = 1; }
				s.next_in = inbuf;
				s.avail_in = (uInt)n;
				have_input = (n > 0);
			}
			s.next_out = outbuf;
			s.avail_out = sizeof(outbuf);
			rc = inflate(&s, Z_NO_FLUSH);
			if(rc != Z_OK && rc != Z_STREAM_END && rc != Z_BUF_ERROR) { ret = -1; break; }
			size_t have = sizeof(outbuf) - s.avail_out;
			if(have > 0 && fwrite(outbuf, 1, have, out) != have) { ret = -1; break; }
			if(rc == Z_STREAM_END) break;
			if(rc == Z_BUF_ERROR && s.avail_in == 0 && eof) { ret = -1; break; }
			if(rc == Z_OK || rc == Z_BUF_ERROR) {
				if(s.avail_in == 0 && eof) { ret = -1; break; }
				continue;
			}
		}
		if(ret != 0) break;
		if(rc != Z_STREAM_END) {
			if(eof && !have_input) { ret = -1; }
			break;
		}
		if(!multiple) break;
		/* more concatenated members? */
		if(s.avail_in == 0) {
			size_t n = fread(inbuf, 1, sizeof(inbuf), in);
			if(ferror(in)) { ret = -1; break; }
			if(n == 0) break;
			s.next_in = inbuf;
			s.avail_in = (uInt)n;
			have_input = 1;
		}
		Bytef* save_next = s.next_in;
		uInt save_avail = s.avail_in;
		rc = inflateReset(&s);
		s.next_in = save_next;
		s.avail_in = save_avail;
		if(rc != Z_OK) { ret = -1; break; }
	}
	inflateEnd(&s);
	return ret;
}

#endif
