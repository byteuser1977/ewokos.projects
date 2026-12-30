#ifndef CLITOOLS_H
#define CLITOOLS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

static inline void* ct_xmalloc(size_t n) {
	void* p = malloc(n ? n : 1);
	if(p == NULL) {
		fprintf(stderr, "out of memory\n");
		exit(2);
	}
	return p;
}

static inline void* ct_xcalloc(size_t n, size_t sz) {
	void* p = calloc(n ? n : 1, sz ? sz : 1);
	if(p == NULL) {
		fprintf(stderr, "out of memory\n");
		exit(2);
	}
	return p;
}

static inline void* ct_xrealloc(void* p, size_t n) {
	void* q = realloc(p, n ? n : 1);
	if(q == NULL) {
		fprintf(stderr, "out of memory\n");
		exit(2);
	}
	return q;
}

static inline char* ct_xstrdup(const char* s) {
	if(s == NULL)
		return NULL;
	size_t n = strlen(s) + 1;
	char* p = (char*)ct_xmalloc(n);
	memcpy(p, s, n);
	return p;
}

static inline char* ct_xstrndup(const char* s, size_t n) {
	char* p = (char*)ct_xmalloc(n + 1);
	memcpy(p, s, n);
	p[n] = 0;
	return p;
}

/* Read one line including its trailing newline (if any). Returns NULL at EOF.
   *out_len (optional) receives the number of bytes read. */
static inline char* ct_readline(FILE* fp, size_t* out_len) {
	size_t cap = 128;
	size_t len = 0;
	char* buf = (char*)ct_xmalloc(cap);
	int c = EOF;
	while((c = fgetc(fp)) != EOF) {
		if(len + 1 >= cap) {
			cap *= 2;
			buf = (char*)ct_xrealloc(buf, cap);
		}
		buf[len++] = (char)c;
		if(c == '\n')
			break;
	}
	if(len == 0 && c == EOF) {
		free(buf);
		if(out_len)
			*out_len = 0;
		return NULL;
	}
	buf[len] = 0;
	if(out_len)
		*out_len = len;
	return buf;
}

/* Strip a trailing "\n" or "\r\n" in place; updates *len when non-NULL. */
static inline void ct_chomp(char* s, size_t* len) {
	size_t n = len != NULL ? *len : strlen(s);
	while(n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r'))
		s[--n] = 0;
	if(len != NULL)
		*len = n;
}

typedef struct {
	char* data;
	size_t len;
	size_t cap;
} CtBuf;

static inline void ct_buf_init(CtBuf* b) {
	b->cap = 64;
	b->len = 0;
	b->data = (char*)ct_xmalloc(b->cap);
	b->data[0] = 0;
}

static inline void ct_buf_reserve(CtBuf* b, size_t extra) {
	if(b->len + extra + 1 <= b->cap)
		return;
	while(b->len + extra + 1 > b->cap)
		b->cap *= 2;
	b->data = (char*)ct_xrealloc(b->data, b->cap);
}

static inline void ct_buf_addn(CtBuf* b, const char* s, size_t n) {
	ct_buf_reserve(b, n);
	memcpy(b->data + b->len, s, n);
	b->len += n;
	b->data[b->len] = 0;
}

static inline void ct_buf_add(CtBuf* b, const char* s) {
	ct_buf_addn(b, s, strlen(s));
}

static inline void ct_buf_addc(CtBuf* b, char c) {
	ct_buf_reserve(b, 1);
	b->data[b->len++] = c;
	b->data[b->len] = 0;
}

static inline void ct_buf_free(CtBuf* b) {
	free(b->data);
	b->data = NULL;
	b->len = b->cap = 0;
}

#endif
