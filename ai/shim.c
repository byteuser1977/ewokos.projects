#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <sys/random.h>
#include <fcntl.h>
#include <dirent.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#include <termios.h>
#ifdef __ewokos__
#include <ewoksys/klog.h>
#endif

/*
 * Return 1 when `path` itself or any existing component is a symbolic link.
 * EwokOS VFS has no symbolic links (symlink() fails with ENOSYS), so this is a
 * defense-in-depth check built on lstat() that also protects host test builds.
 * Fails closed (returns 1) when allocation fails.
 */
static int path_has_symlink(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return 0;
    }
    size_t len = strlen(path);
    char *buf = (char *)malloc(len + 1);
    if (buf == NULL) {
        return 1;
    }
    size_t w = 0;
    int found = 0;
    for (size_t i = 0; i <= len; i++) {
        char c = path[i];
        if (c == '/' || c == '\0') {
            if (w > 0) {
                buf[w] = '\0';
                struct stat st;
                if (lstat(buf, &st) == 0) {
                    if (S_ISLNK(st.st_mode)) {
                        found = 1;
                        break;
                    }
                } else {
                    break; /* first missing component: nothing deeper can exist */
                }
            }
            if (c == '\0') {
                break;
            }
            if (w < len) {
                buf[w++] = '/';
            }
        } else {
            if (w < len) {
                buf[w++] = c;
            }
        }
    }
    free(buf);
    return found;
}

int ai_shim_is_symlink(const char *path) {
    return path_has_symlink(path);
}

/* stat() mode extraction lives in C so Rust never lays out struct stat. */
int ai_shim_stat_mode(const char *path, uint32_t *mode_out) {
    struct stat st;
    if (path == NULL || mode_out == NULL) {
        return -1;
    }
    if (path_has_symlink(path)) {
        return -1;
    }
    if (lstat(path, &st) != 0) {
        return -1;
    }
    *mode_out = (uint32_t)(st.st_mode & 07777);
    return 0;
}

int ai_shim_chmod_0600(const char *path) {
    if (path == NULL) {
        return -1;
    }
    if (path_has_symlink(path)) {
        return -1;
    }
    return chmod(path, 0600);
}

int ai_shim_unlink(const char *path) {
    if (path == NULL) {
        return -1;
    }
    return unlink(path);
}

int ai_shim_rename(const char *from, const char *to) {
    if (from == NULL || to == NULL) {
        return -1;
    }
    return rename(from, to);
}

int ai_shim_open_read(const char *path) {
    if (path == NULL) {
        return -1;
    }
    if (path_has_symlink(path)) {
        return -1;
    }
    return open(path, O_RDONLY | O_NOFOLLOW);
}

/*
 * Open for writing with O_CREAT plus O_TRUNC (append == 0) or O_APPEND
 * (append != 0), and force 0600 on both newly created and pre-existing files
 * so umask or stale permissions can never widen access. Symlink components
 * are rejected and the final open uses O_NOFOLLOW (AUD-M3).
 * Returns fd (>= 0) or -1 on error.
 */
int ai_shim_open_write_0600(const char *path, int append) {
    int flags = O_WRONLY | O_CREAT | O_NOFOLLOW | (append ? O_APPEND : O_TRUNC);
    int fd;
    if (path == NULL) {
        return -1;
    }
    if (path_has_symlink(path)) {
        return -1;
    }
    fd = open(path, flags, 0600);
    if (fd < 0) {
        return -1;
    }
    if (fchmod(fd, 0600) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

/*
 * Create a brand-new file with 0600 permissions using O_CREAT|O_EXCL|O_NOFOLLOW.
 * Used for unique temporary files in atomic write_file_0600 (AUD-M3): a
 * pre-created file or symlink at `path` makes open fail with EEXIST instead of
 * being overwritten or followed.
 */
int ai_shim_open_excl_0600(const char *path) {
    int fd;
    if (path == NULL) {
        return -1;
    }
    if (path_has_symlink(path)) {
        return -1;
    }
    fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) {
        return -1;
    }
    if (fchmod(fd, 0600) != 0) {
        close(fd);
        unlink(path);
        return -1;
    }
    return fd;
}

/* Single read() retrying EINTR; returns bytes read (0 == EOF) or -1 on error. */
ssize_t ai_shim_read_once(int fd, void *buf, size_t len) {
    ssize_t n;
    if (len == 0) {
        return 0;
    }
    if (buf == NULL) {
        return -1;
    }
    do {
        n = read(fd, buf, len);
    } while (n < 0 && errno == EINTR);
    return n;
}

/* Write all len bytes to fd, retrying EINTR and short writes; 0 ok, -1 error. */
int ai_shim_write_all(int fd, const void *buf, size_t len) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t off = 0;
    if (len > 0 && buf == NULL) {
        return -1;
    }
    while (off < len) {
        ssize_t n = write(fd, p + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (n == 0) {
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

/*
 * Recursive mkdir -p with 0700. Newly created directories and existing ".ai"
 * directories are always tightened to 0700; an existing final target is
 * tightened only when tighten_existing != 0. Pre-existing non-.ai ancestors
 * (such as $HOME=/home/root or /tmp) are never chmodded.
 */
int ai_shim_mkdir_p_0700(const char *path, int tighten_existing) {
    if (path == NULL || path[0] == '\0') {
        return -1;
    }
    if (path_has_symlink(path)) {
        return -1;
    }
    size_t len = strlen(path);
    char *buf = (char *)malloc(len + 1);
    if (buf == NULL) {
        return -1;
    }

    /* Collapse repeated '/' and strip trailing '/' (except root). */
    size_t w = 0;
    for (size_t r = 0; r < len; r++) {
        char c = path[r];
        if (c == '/' && w > 0 && buf[w - 1] == '/') {
            continue;
        }
        buf[w++] = c;
    }
    while (w > 1 && buf[w - 1] == '/') {
        w--;
    }
    buf[w] = '\0';

    if (strcmp(buf, "/") == 0 || strcmp(buf, ".") == 0 || strcmp(buf, "..") == 0) {
        struct stat st;
        int rc = (lstat(buf, &st) == 0 && S_ISDIR(st.st_mode) && !S_ISLNK(st.st_mode)) ? 0 : -1;
        free(buf);
        return rc;
    }

    int rc = 0;
    size_t pos = (buf[0] == '/') ? 1 : 0;
    while (pos <= w) {
        size_t end = pos;
        while (end < w && buf[end] != '/') {
            end++;
        }
        int is_final = (end == w);
        char saved = buf[end];
        buf[end] = '\0';

        const char *base = &buf[pos];
        if (strcmp(base, ".") != 0 && strcmp(base, "..") != 0) {
            struct stat st;
            int created = 0;
            int ok = 0;
            if (mkdir(buf, 0700) == 0) {
                created = 1;
                ok = 1;
            } else if (lstat(buf, &st) == 0 && S_ISDIR(st.st_mode) && !S_ISLNK(st.st_mode)) {
                ok = 1;
            }
            if (!ok) {
                rc = -1;
            } else if (created || (is_final && tighten_existing != 0) ||
                       strcmp(base, ".ai") == 0) {
                if (chmod(buf, 0700) != 0) {
                    rc = -1;
                }
            }
        } else {
            struct stat st;
            if (lstat(buf, &st) != 0 || !S_ISDIR(st.st_mode) || S_ISLNK(st.st_mode)) {
                rc = -1;
            }
        }

        buf[end] = saved;
        if (rc != 0 || is_final) {
            break;
        }
        pos = end + 1;
    }

    free(buf);
    return rc;
}

typedef int (*ai_shim_list_cb)(const char *name, void *user_data);

/* Enumerate names excluding "." and ".."; cb returns 0 to continue. */
int ai_shim_list_dir(const char *path, ai_shim_list_cb cb, void *user_data) {
    if (path == NULL || cb == NULL) {
        return -1;
    }
    if (path_has_symlink(path)) {
        return -1;
    }
    DIR *dir = opendir(path);
    if (dir == NULL) {
        return -1;
    }
    int rc = 0;
    struct dirent *de;
    while ((de = readdir(dir)) != NULL) {
        const size_t cap = sizeof(de->d_name);
        size_t n = 0;
        while (n < cap && de->d_name[n] != '\0') {
            n++;
        }
        if ((n == 1 && de->d_name[0] == '.') ||
            (n == 2 && de->d_name[0] == '.' && de->d_name[1] == '.')) {
            continue;
        }
        char namebuf[sizeof(de->d_name) + 1];
        memcpy(namebuf, de->d_name, n);
        namebuf[n] = '\0';
        if (cb(namebuf, user_data) != 0) {
            rc = -1;
            break;
        }
    }
    if (closedir(dir) != 0 && rc == 0) {
        rc = -1;
    }
    return rc;
}

/* Wraps EwokOS's variadic setenv macro / glibc setenv() function. */
int ai_shim_setenv(const char *key, const char *value, int overwrite) {
    if (key == NULL || value == NULL) {
        return -1;
    }
    return setenv(key, value, overwrite);
}

int ai_shim_getcwd(char *buf, size_t size) {
    if (buf == NULL || size == 0) {
        return -1;
    }
    if (getcwd(buf, size) == NULL) {
        return -1;
    }
    return 0;
}

int ai_shim_clock_realtime_ms(uint64_t *out_ms) {
    struct timespec ts;
    if (out_ms == NULL) {
        return -1;
    }
    if (clock_gettime(CLOCK_REALTIME, &ts) != 0) {
        time_t t = time(NULL);
        if (t == (time_t)-1) {
            return -1;
        }
        ts.tv_sec = t;
        ts.tv_nsec = 0;
    }
    int64_t ms = (int64_t)ts.tv_sec * 1000 + (int64_t)(ts.tv_nsec / 1000000L);
    *out_ms = ms > 0 ? (uint64_t)ms : 0;
    return 0;
}

int ai_shim_sleep_ms(uint64_t ms) {
    struct timespec req;
    struct timespec rem;
    req.tv_sec = (time_t)(ms / 1000ULL);
    req.tv_nsec = (long)((ms % 1000ULL) * 1000000ULL);
    while (nanosleep(&req, &rem) != 0) {
        if (errno != EINTR) {
            return -1;
        }
        req = rem;
    }
    return 0;
}

/* libc getentropy() limits requests to <= 256 bytes; fail closed on any error. */
int ai_shim_set_stdin_echo(int enabled) {
    struct termios tio;
    if (tcgetattr(0, &tio) != 0) {
        return 0;
    }
    if (enabled) {
        tio.c_lflag |= ECHO;
    } else {
        tio.c_lflag &= ~ECHO;
    }
    return tcsetattr(0, TCSANOW, &tio) == 0 ? 1 : 0;
}

void ai_shim_klog(const char *msg) {
    if (msg == NULL) {
        return;
    }
#ifdef __ewokos__
    klog("%s", msg);
#else
    (void)msg;
#endif
}

int ai_shim_getentropy(void *buf, size_t len) {
    unsigned char *p = (unsigned char *)buf;
    if (buf == NULL && len > 0) {
        return -1;
    }
    while (len > 0) {
        size_t chunk = len > 256 ? 256 : len;
        if (getentropy(p, chunk) != 0) {
            return -1;
        }
        p += chunk;
        len -= chunk;
    }
    return 0;
}

/*
 * Streaming callback bridge for tinyhttpsc HttpsResponseReadBodyStream.
 * tinyhttpsc callback contract: 0 continues, non-zero aborts; tinyhttpsc's
 * stream reader then returns 0 on natural EOF or the non-zero callback result
 * on abort. We translate a caller non-zero callback return into -1 with
 * user_aborted=1 and map (ret == 0 || user_aborted) to bridge success (0),
 * while a genuine transport failure with no user abort returns -1 (error).
 */
typedef int (*ai_shim_stream_cb)(const char *data, int size, void *user_data);
typedef int (*ai_shim_read_stream_fn)(void *response, ai_shim_stream_cb cb, void *user_data);

typedef struct {
    ai_shim_stream_cb cb;
    void *user_data;
    int user_aborted;
} ai_shim_stream_bridge_ctx;

static int ai_shim_stream_bridge_cb(const char *data, int size, void *p) {
    ai_shim_stream_bridge_ctx *ctx = (ai_shim_stream_bridge_ctx *)p;
    if (ctx == NULL || ctx->cb == NULL) {
        return -1;
    }
    int r = ctx->cb(data, size, ctx->user_data);
    if (r != 0) {
        ctx->user_aborted = 1;
        return -1;
    }
    return 0;
}

int ai_shim_https_read_body_stream(ai_shim_read_stream_fn read_stream_fn,
                                   void *response,
                                   ai_shim_stream_cb cb,
                                   void *user_data) {
    if (read_stream_fn == NULL || cb == NULL || response == NULL) {
        return -1;
    }
    ai_shim_stream_bridge_ctx bctx;
    bctx.cb = cb;
    bctx.user_data = user_data;
    bctx.user_aborted = 0;

    int ret = read_stream_fn(response, ai_shim_stream_bridge_cb, &bctx);
    if (ret == 0 || bctx.user_aborted) {
        return 0;
    }
    return -1;
}
