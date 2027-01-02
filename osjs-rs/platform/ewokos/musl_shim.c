/* Linux aarch64-musl <-> EwokOS ABI translation layer.
 *
 * Rust code compiled for `aarch64-unknown-linux-musl` (with `-C panic=abort`
 * and `-C target-feature=-crt-static`) emits zero raw `svc` instructions; all
 * OS interactions pass through standard C symbols. Symbols whose struct layout,
 * flag bits, or errno numbering differ from EwokOS's Newlib libc are renamed
 * to `__musl_*` via `objcopy --redefine-syms musl_redefine.syms` and resolved
 * here against EwokOS's real syscalls and libc.
 */
#include <ewoksys/trunkmem.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include <ewoksys/fsinfo.h>
#include <ewoksys/klog.h>
#include <ewoksys/thread.h>
#include <ewoksys/vfs.h>

/* ============================================================================
 * 1. Unified TPIDR_EL0 TLS block (EwokOS emutls + Rust native AArch64 ELF TLS)
 * ============================================================================
 * EwokOS's libewoksys stores `emutls_block_t` (24 bytes) directly at TPIDR_EL0.
 * Our linker script aligns `.tdata` to 64 bytes, so AArch64 Variant I TLS
 * accesses Rust thread-locals at `TPIDR_EL0 + 64 .. TPIDR_EL0 + 64 + memsz`.
 */
extern uint8_t __ewok_tdata_start[];
extern uint8_t __ewok_tdata_end[];
extern uint8_t __ewok_tbss_end[];

typedef struct {
    void**   slots;
    void**   chunks;
    uint32_t capacity;
    int32_t  tid;
} ewok_emutls_header_t;

#define EWOK_TLS_OFFSET 64u

static inline void* read_tpidr_el0(void) {
    uintptr_t v;
    __asm__ volatile("mrs %0, tpidr_el0" : "=r"(v));
    return (void*)v;
}

static inline void write_tpidr_el0(void* v) {
    __asm__ volatile("msr tpidr_el0, %0" :: "r"((uintptr_t)v));
}

void ewok_tls_init_current_thread(void) {
    uintptr_t tdata_start = (uintptr_t)__ewok_tdata_start;
    uintptr_t tdata_end   = (uintptr_t)__ewok_tdata_end;
    uintptr_t tbss_end    = (uintptr_t)__ewok_tbss_end;
    size_t tdata_size = (tdata_end >= tdata_start) ? (size_t)(tdata_end - tdata_start) : 0u;
    size_t tls_memsz  = (tbss_end  >= tdata_start) ? (size_t)(tbss_end  - tdata_start) : 0u;

    size_t total = EWOK_TLS_OFFSET + tls_memsz + 64u;
    uint8_t* block = (uint8_t*)calloc(1, total);
    if (block == NULL) return;

    void* old = read_tpidr_el0();
    if (old != NULL) {
        memcpy(block, old, sizeof(ewok_emutls_header_t));
    } else {
        ewok_emutls_header_t* hdr = (ewok_emutls_header_t*)block;
        hdr->tid = -1;
    }

    if (tdata_size > 0) {
        memcpy(block + EWOK_TLS_OFFSET, __ewok_tdata_start, tdata_size);
    }

    write_tpidr_el0(block);
}

/* ============================================================================
 * 2. Errno translation (EwokOS numbering <-> Linux standard errno)
 * ============================================================================ */
#define LINUX_EPERM        1
#define LINUX_ENOENT       2
#define LINUX_ESRCH        3
#define LINUX_EINTR        4
#define LINUX_EIO          5
#define LINUX_ENXIO        6
#define LINUX_E2BIG        7
#define LINUX_ENOEXEC      8
#define LINUX_EBADF        9
#define LINUX_ECHILD       10
#define LINUX_EAGAIN       11
#define LINUX_ENOMEM       12
#define LINUX_EACCES       13
#define LINUX_EFAULT       14
#define LINUX_EBUSY        16
#define LINUX_EEXIST       17
#define LINUX_EXDEV        18
#define LINUX_ENODEV       19
#define LINUX_ENOTDIR      20
#define LINUX_EISDIR       21
#define LINUX_EINVAL       22
#define LINUX_ENFILE       23
#define LINUX_EMFILE       24
#define LINUX_ENOTTY       25
#define LINUX_EFBIG        27
#define LINUX_ENOSPC       28
#define LINUX_ESPIPE       29
#define LINUX_EROFS        30
#define LINUX_EMLINK       31
#define LINUX_EPIPE        32
#define LINUX_EDOM         33
#define LINUX_ERANGE       34
#define LINUX_EDEADLK      35
#define LINUX_ENAMETOOLONG 36
#define LINUX_ENOLCK       37
#define LINUX_ENOSYS       38
#define LINUX_ENOTEMPTY    39
#define LINUX_EILSEQ       84
#define LINUX_EOPNOTSUPP   95
#define LINUX_EAFNOSUPPORT 97
#define LINUX_ETIMEDOUT    110

static __thread int g_musl_errno = 0;

static int ewok_to_linux_errno(int e) {
    switch (e) {
    case 0:            return 0;
    case EAGAIN:       return LINUX_EAGAIN;
    case ENOTEMPTY:    return LINUX_ENOTEMPTY;
    case ENOENT:       return LINUX_ENOENT;
    case EPERM:        return LINUX_EPERM;
    case ERANGE:       return LINUX_ERANGE;
    case ETIMEDOUT:    return LINUX_ETIMEDOUT;
    case EEXIST:       return LINUX_EEXIST;
    case EINVAL:       return LINUX_EINVAL;
    case ENOMEM:       return LINUX_ENOMEM;
    case EBUSY:        return LINUX_EBUSY;
    case EIO:          return LINUX_EIO;
    case EBADF:        return LINUX_EBADF;
    case EINTR:        return LINUX_EINTR;
    case EPIPE:        return LINUX_EPIPE;
    case E2BIG:        return LINUX_E2BIG;
    case EACCES:       return LINUX_EACCES;
    case ECHILD:       return LINUX_ECHILD;
    case EDEADLK:      return LINUX_EDEADLK;
    case EFAULT:       return LINUX_EFAULT;
    case EMFILE:       return LINUX_EMFILE;
    case EMLINK:       return LINUX_EMLINK;
    case ENAMETOOLONG: return LINUX_ENAMETOOLONG;
    case ENFILE:       return LINUX_ENFILE;
    case ENODEV:       return LINUX_ENODEV;
    case ENOEXEC:      return LINUX_ENOEXEC;
    case ENOLCK:       return LINUX_ENOLCK;
    case ENOSYS:       return LINUX_ENOSYS;
    case ENOSPC:       return LINUX_ENOSPC;
    case ENOTTY:       return LINUX_ENOTTY;
    case EISDIR:       return LINUX_EISDIR;
    case ENOTDIR:      return LINUX_ENOTDIR;
    case ENXIO:        return LINUX_ENXIO;
    case ESRCH:        return LINUX_ESRCH;
    case EILSEQ:       return LINUX_EILSEQ;
    case EFBIG:        return LINUX_EFBIG;
    case EROFS:        return LINUX_EROFS;
    case ESPIPE:       return LINUX_ESPIPE;
    case EXDEV:        return LINUX_EXDEV;
    case EDOM:         return LINUX_EDOM;
    default:           return e;
    }
}

static inline void set_musl_errno_from_ewok(void) {
    g_musl_errno = ewok_to_linux_errno(errno);
}

int* __musl_errno_location(void) {
    return &g_musl_errno;
}

int __musl_strerror_r(int errnum, char* buf, size_t buflen) {
    if (buf == NULL || buflen == 0) return LINUX_ERANGE;
    snprintf(buf, buflen, "errno %d", errnum);
    return 0;
}

/* ============================================================================
 * 3. open / openat / fcntl / pipe2 / dup3 / ioctl (flag bit translation)
 * ============================================================================ */
#define LINUX_O_CREAT     00000100
#define LINUX_O_EXCL      00000200
#define LINUX_O_NOCTTY    00000400
#define LINUX_O_TRUNC     00001000
#define LINUX_O_APPEND    00002000
#define LINUX_O_NONBLOCK  00004000
#define LINUX_O_DIRECTORY 00040000   /* Linux aarch64 */
#define LINUX_O_NOFOLLOW  00100000   /* Linux aarch64 */
#define LINUX_O_CLOEXEC   02000000

static int linux_to_ewok_oflags(int lf) {
    int ef = lf & 3; /* O_RDONLY=0, O_WRONLY=1, O_RDWR=2 match */
    if (lf & LINUX_O_CREAT)     ef |= O_CREAT;
    if (lf & LINUX_O_EXCL)      ef |= O_EXCL;
    if (lf & LINUX_O_NOCTTY)    ef |= O_NOCTTY;
    if (lf & LINUX_O_TRUNC)     ef |= O_TRUNC;
    if (lf & LINUX_O_APPEND)    ef |= O_APPEND;
    if (lf & LINUX_O_NONBLOCK)  ef |= O_NONBLOCK;
    if (lf & LINUX_O_DIRECTORY) ef |= O_DIRECTORY;
    if (lf & LINUX_O_NOFOLLOW)  ef |= O_NOFOLLOW;
    if (lf & LINUX_O_CLOEXEC)   ef |= O_CLOEXEC;
    return ef;
}

static int ewok_to_linux_oflags(int ef) {
    int lf = ef & 3;
    if (ef & O_CREAT)     lf |= LINUX_O_CREAT;
    if (ef & O_EXCL)      lf |= LINUX_O_EXCL;
    if (ef & O_NOCTTY)    lf |= LINUX_O_NOCTTY;
    if (ef & O_TRUNC)     lf |= LINUX_O_TRUNC;
    if (ef & O_APPEND)    lf |= LINUX_O_APPEND;
    if (ef & O_NONBLOCK)  lf |= LINUX_O_NONBLOCK;
    if (ef & O_DIRECTORY) lf |= LINUX_O_DIRECTORY;
    if (ef & O_NOFOLLOW)  lf |= LINUX_O_NOFOLLOW;
    if (ef & O_CLOEXEC)   lf |= LINUX_O_CLOEXEC;
    return lf;
}

int __musl_open(const char* pathname, int flags, ...) {
    mode_t mode = 0;
    if (flags & LINUX_O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, unsigned int);
        va_end(ap);
    }
    int fd = open(pathname, linux_to_ewok_oflags(flags), mode);
    if (fd < 0) set_musl_errno_from_ewok();
    return fd;
}

int __musl_openat(int dirfd, const char* pathname, int flags, ...) {
    mode_t mode = 0;
    if (flags & LINUX_O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, unsigned int);
        va_end(ap);
    }
    int ef = linux_to_ewok_oflags(flags);
    (void)dirfd;
    int fd = open(pathname, ef, mode);
    if (fd < 0) set_musl_errno_from_ewok();
    return fd;
}

int __musl_fcntl(int fd, int cmd, ...) {
    va_list ap;
    va_start(ap, cmd);
    intptr_t arg = va_arg(ap, intptr_t);
    va_end(ap);

    int rc = -1;
    switch (cmd) {
    case 0: /* LINUX F_DUPFD */
        rc = fcntl(fd, F_DUPFD, (int)arg);
        break;
    case 1030: /* LINUX F_DUPFD_CLOEXEC */
        rc = fcntl(fd, F_DUPFD_CLOEXEC, (int)arg);
        break;
    case 1: /* F_GETFD */
        rc = fcntl(fd, F_GETFD);
        break;
    case 2: /* F_SETFD */
        rc = fcntl(fd, F_SETFD, (int)arg);
        break;
    case 3: /* F_GETFL */
        rc = fcntl(fd, F_GETFL);
        if (rc >= 0) return ewok_to_linux_oflags(rc);
        break;
    case 4: /* F_SETFL */
        rc = fcntl(fd, F_SETFL, linux_to_ewok_oflags((int)arg));
        break;
    default:
        g_musl_errno = LINUX_ENOSYS;
        return -1;
    }
    if (rc < 0) set_musl_errno_from_ewok();
    return rc;
}

int __musl_ioctl(int fd, unsigned long req, ...) {
    /* FIOCLEX = 0x5451, FIONCLEX = 0x5450, FIONBIO = 0x5421 */
    va_list ap;
    va_start(ap, req);
    void* arg = va_arg(ap, void*);
    va_end(ap);

    if (req == 0x5451UL) {
        return fcntl(fd, F_SETFD, FD_CLOEXEC);
    }
    if (req == 0x5450UL) {
        return fcntl(fd, F_SETFD, 0);
    }
    if (req == 0x5421UL && arg != NULL) {
        int nb = *(int*)arg;
        int cur = fcntl(fd, F_GETFL);
        if (cur < 0) { set_musl_errno_from_ewok(); return -1; }
        int rc = fcntl(fd, F_SETFL, nb ? (cur | O_NONBLOCK) : (cur & ~O_NONBLOCK));
        if (rc < 0) set_musl_errno_from_ewok();
        return rc;
    }
    g_musl_errno = LINUX_ENOTTY;
    return -1;
}

int __musl_pipe2(int pipefd[2], int flags) {
    int rc = pipe(pipefd);
    if (rc < 0) { set_musl_errno_from_ewok(); return -1; }
    if (flags & LINUX_O_CLOEXEC) {
        fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
        fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);
    }
    if (flags & LINUX_O_NONBLOCK) {
        fcntl(pipefd[0], F_SETFL, O_NONBLOCK);
        fcntl(pipefd[1], F_SETFL, O_NONBLOCK);
    }
    return 0;
}

int __musl_dup3(int oldfd, int newfd, int flags) {
    if (oldfd == newfd) { g_musl_errno = LINUX_EINVAL; return -1; }
    int rc = dup2(oldfd, newfd);
    if (rc < 0) { set_musl_errno_from_ewok(); return -1; }
    if (flags & LINUX_O_CLOEXEC) fcntl(rc, F_SETFD, FD_CLOEXEC);
    return rc;
}

/* ============================================================================
 * 4. struct stat translation (Linux aarch64 128-byte layout)
 * ============================================================================ */
typedef struct {
    uint64_t st_dev;
    uint64_t st_ino;
    uint32_t st_mode;
    uint32_t st_nlink;
    uint32_t st_uid;
    uint32_t st_gid;
    uint64_t st_rdev;
    uint64_t __pad1;
    int64_t  st_size;
    int32_t  st_blksize;
    int32_t  __pad2;
    int64_t  st_blocks;
    struct timespec st_atim;
    struct timespec st_mtim;
    struct timespec st_ctim;
    uint32_t _reserved[2];
} musl_stat_t;

static void ewok_stat_to_musl(const struct stat* src, musl_stat_t* dst) {
    memset(dst, 0, sizeof(*dst));
    dst->st_dev          = (uint64_t)src->st_dev;
    dst->st_ino          = (uint64_t)src->st_ino;
    dst->st_mode         = (uint32_t)src->st_mode;
    dst->st_nlink        = (uint32_t)src->st_nlink;
    dst->st_uid          = (uint32_t)src->st_uid;
    dst->st_gid          = (uint32_t)src->st_gid;
    dst->st_rdev         = (uint64_t)src->st_rdev;
    dst->st_size         = (int64_t)src->st_size;
    dst->st_blksize      = (int32_t)(src->st_blksize ? src->st_blksize : 4096);
    dst->st_blocks       = (int64_t)src->st_blocks;
    dst->st_atim.tv_sec  = (long)src->st_atime;
    dst->st_mtim.tv_sec  = (long)src->st_mtime;
    dst->st_ctim.tv_sec  = (long)src->st_ctime;
}

int __musl_stat(const char* path, musl_stat_t* out) {
    struct stat st;
    int rc = stat(path, &st);
    if (rc < 0) { set_musl_errno_from_ewok(); return -1; }
    if (out != NULL) ewok_stat_to_musl(&st, out);
    return 0;
}

int __musl_lstat(const char* path, musl_stat_t* out) {
    struct stat st;
    int rc = lstat(path, &st);
    if (rc < 0) { set_musl_errno_from_ewok(); return -1; }
    if (out != NULL) ewok_stat_to_musl(&st, out);
    return 0;
}

int __musl_fstat(int fd, musl_stat_t* out) {
    struct stat st;
    int rc = fstat(fd, &st);
    if (rc < 0) { set_musl_errno_from_ewok(); return -1; }
    if (out != NULL) ewok_stat_to_musl(&st, out);
    return 0;
}

int __musl_fstatat(int dirfd, const char* path, musl_stat_t* out, int flags) {
    struct stat st;
    int rc = fstatat(dirfd, path, &st, flags);
    if (rc < 0) { set_musl_errno_from_ewok(); return -1; }
    if (out != NULL) ewok_stat_to_musl(&st, out);
    return 0;
}

/* ============================================================================
 * 5. opendir / readdir / closedir (Linux struct dirent d_type translation)
 * ============================================================================ */
typedef struct {
    uint64_t d_ino;
    int64_t  d_off;
    uint16_t d_reclen;
    uint8_t  d_type;
    char     d_name[256];
} musl_dirent_t;

typedef struct {
    DIR*          raw;
    musl_dirent_t cur;
} musl_dir_t;

static uint8_t ewok_dtype_to_linux(uint8_t t) {
    switch (FS_BASE_TYPE(t)) {
    case FS_TYPE_DIR:   return 4;  /* DT_DIR  */
    case FS_TYPE_FILE:  return 8;  /* DT_REG  */
    case FS_TYPE_LINK:  return 10; /* DT_LNK  */
    case FS_TYPE_PIPE:  return 1;  /* DT_FIFO */
    case FS_TYPE_CHAR:  return 2;  /* DT_CHR  */
    case FS_TYPE_BLOCK: return 6;  /* DT_BLK  */
    default:            return 0;  /* DT_UNKNOWN */
    }
}

void* __musl_opendir(const char* name) {
    DIR* d = opendir(name);
    if (d == NULL) { set_musl_errno_from_ewok(); return NULL; }
    musl_dir_t* md = (musl_dir_t*)calloc(1, sizeof(*md));
    if (md == NULL) { closedir(d); g_musl_errno = LINUX_ENOMEM; return NULL; }
    md->raw = d;
    return md;
}

void* __musl_fdopendir(int fd) {
    DIR* d = fdopendir(fd);
    if (d == NULL) { set_musl_errno_from_ewok(); return NULL; }
    musl_dir_t* md = (musl_dir_t*)calloc(1, sizeof(*md));
    if (md == NULL) { closedir(d); g_musl_errno = LINUX_ENOMEM; return NULL; }
    md->raw = d;
    return md;
}

musl_dirent_t* __musl_readdir(void* dirp) {
    if (dirp == NULL) { g_musl_errno = LINUX_EBADF; return NULL; }
    musl_dir_t* md = (musl_dir_t*)dirp;
    struct dirent* e = readdir(md->raw);
    if (e == NULL) return NULL;
    memset(&md->cur, 0, sizeof(md->cur));
    md->cur.d_ino    = (uint64_t)e->d_ino;
    md->cur.d_off    = (int64_t)e->d_off;
    md->cur.d_type   = ewok_dtype_to_linux(e->d_type);
    strncpy(md->cur.d_name, e->d_name, sizeof(md->cur.d_name) - 1);
    md->cur.d_reclen = (uint16_t)sizeof(musl_dirent_t);
    return &md->cur;
}

int __musl_readdir_r(void* dirp, musl_dirent_t* entry, musl_dirent_t** result) {
    musl_dirent_t* e = __musl_readdir(dirp);
    if (e == NULL) {
        if (result != NULL) *result = NULL;
        return 0;
    }
    if (entry != NULL) *entry = *e;
    if (result != NULL) *result = entry;
    return 0;
}

int __musl_closedir(void* dirp) {
    if (dirp == NULL) return 0;
    musl_dir_t* md = (musl_dir_t*)dirp;
    int rc = closedir(md->raw);
    free(md);
    if (rc < 0) set_musl_errno_from_ewok();
    return rc;
}

int __musl_dirfd(void* dirp) {
    if (dirp == NULL) { g_musl_errno = LINUX_EINVAL; return -1; }
    musl_dir_t* md = (musl_dir_t*)dirp;
    int fd = dirfd(md->raw);
    if (fd < 0) set_musl_errno_from_ewok();
    return fd;
}

/* ============================================================================
 * 6. poll / ppoll (Linux POLLIN=1/POLLOUT=4/POLLERR=8/POLLHUP=16 translation)
 * ============================================================================ */
typedef struct {
    int   fd;
    short events;
    short revents;
} musl_pollfd_t;

int __musl_poll(musl_pollfd_t* fds, unsigned long nfds, int timeout) {
    if (nfds == 0) {
        if (timeout > 0) usleep((useconds_t)timeout * 1000u);
        return 0;
    }
    struct pollfd stack_pfds[16];
    struct pollfd* pfds = nfds <= 16 ? stack_pfds
                                     : (struct pollfd*)calloc(nfds, sizeof(*pfds));
    if (pfds == NULL) { g_musl_errno = LINUX_ENOMEM; return -1; }

    for (unsigned long i = 0; i < nfds; i++) {
        pfds[i].fd = fds[i].fd;
        short ev = 0;
        if (fds[i].events & 0x0001) ev |= POLLIN;
        if (fds[i].events & 0x0004) ev |= POLLOUT;
        pfds[i].events  = ev;
        pfds[i].revents = 0;
    }
    int rc = poll(pfds, (nfds_t)nfds, timeout);
    if (rc < 0) {
        set_musl_errno_from_ewok();
    } else {
        for (unsigned long i = 0; i < nfds; i++) {
            short rev = 0;
            if (pfds[i].revents & POLLIN)   rev |= 0x0001;
            if (pfds[i].revents & POLLOUT)  rev |= 0x0004;
            if (pfds[i].revents & POLLERR)  rev |= 0x0008;
            if (pfds[i].revents & POLLHUP)  rev |= 0x0010;
            if (pfds[i].revents & POLLNVAL) rev |= 0x0020;
            fds[i].revents = rev;
        }
    }
    if (pfds != stack_pfds) free(pfds);
    return rc;
}

int __musl_ppoll(musl_pollfd_t* fds, unsigned long nfds,
                 const struct timespec* tmo, const void* sigmask) {
    (void)sigmask;
    int ms = -1;
    if (tmo != NULL) {
        ms = (int)(tmo->tv_sec * 1000L + tmo->tv_nsec / 1000000L);
        if (ms < 0) ms = 0;
    }
    return __musl_poll(fds, nfds, ms);
}

/* ============================================================================
 * 7. Linux futex & syscall() emulation
 * ============================================================================ */
#define FUTEX_BUCKETS 64u

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
} futex_bucket_t;

static futex_bucket_t g_futex_buckets[FUTEX_BUCKETS];

static inline futex_bucket_t* futex_bucket(const volatile uint32_t* uaddr) {
    uintptr_t h = (uintptr_t)uaddr >> 2;
    h ^= h >> 12;
    return &g_futex_buckets[h & (FUTEX_BUCKETS - 1u)];
}

static long emulate_futex(uint32_t* uaddr, int op, uint32_t val,
                          const struct timespec* timeout) {
    int cmd = op & 0x7F; /* strip FUTEX_PRIVATE_FLAG (128) & FUTEX_CLOCK_REALTIME (256) */
    futex_bucket_t* b = futex_bucket(uaddr);

    if (cmd == 0 /* FUTEX_WAIT */ || cmd == 9 /* FUTEX_WAIT_BITSET */) {
        pthread_mutex_lock(&b->mu);
        uint32_t cur = __atomic_load_n(uaddr, __ATOMIC_SEQ_CST);
        if (cur != val) {
            pthread_mutex_unlock(&b->mu);
            g_musl_errno = LINUX_EAGAIN;
            return -1;
        }
        int rc = 0;
        if (timeout != NULL) {
            struct timespec abs_ts;
            if (cmd == 9) {
                /* FUTEX_WAIT_BITSET passes an absolute deadline. */
                abs_ts = *timeout;
            } else {
                clock_gettime(CLOCK_REALTIME, &abs_ts);
                abs_ts.tv_sec  += timeout->tv_sec;
                abs_ts.tv_nsec += timeout->tv_nsec;
                if (abs_ts.tv_nsec >= 1000000000L) {
                    abs_ts.tv_sec  += 1;
                    abs_ts.tv_nsec -= 1000000000L;
                }
            }
            rc = pthread_cond_timedwait(&b->cv, &b->mu, &abs_ts);
        } else {
            rc = pthread_cond_wait(&b->cv, &b->mu);
        }
        pthread_mutex_unlock(&b->mu);
        if (rc == ETIMEDOUT) {
            g_musl_errno = LINUX_ETIMEDOUT;
            return -1;
        }
        return 0;
    }

    if (cmd == 1 /* FUTEX_WAKE */ || cmd == 10 /* FUTEX_WAKE_BITSET */) {
        pthread_mutex_lock(&b->mu);
        if (val <= 1) pthread_cond_signal(&b->cv);
        else          pthread_cond_broadcast(&b->cv);
        pthread_mutex_unlock(&b->mu);
        return (long)(val > 0 ? 1 : 0);
    }

    g_musl_errno = LINUX_ENOSYS;
    return -1;
}

extern int getentropy(void* buf, size_t len);

ssize_t __musl_getrandom(void* buf, size_t buflen, unsigned int flags) {
    (void)flags;
    if (buf == NULL) { g_musl_errno = LINUX_EFAULT; return -1; }
    if (getentropy(buf, buflen > 256 ? 256 : buflen) == 0) {
        uint8_t* p = (uint8_t*)buf;
        size_t off = buflen > 256 ? 256 : buflen;
        while (off < buflen) {
            size_t n = buflen - off;
            if (n > 256) n = 256;
            if (getentropy(p + off, n) != 0) break;
            off += n;
        }
        return (ssize_t)off;
    }
    /* Deterministic fallback seeded from monotonic clock if /dev/urandom absent */
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint64_t x = ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec ^ (uintptr_t)buf;
    uint8_t* p = (uint8_t*)buf;
    for (size_t i = 0; i < buflen; i++) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        p[i] = (uint8_t)(x & 0xFFu);
    }
    return (ssize_t)buflen;
}

long __musl_syscall(long number, ...) {
    va_list ap;
    va_start(ap, number);
    long a0 = va_arg(ap, long);
    long a1 = va_arg(ap, long);
    long a2 = va_arg(ap, long);
    long a3 = va_arg(ap, long);
    long a4 = va_arg(ap, long);
    long a5 = va_arg(ap, long);
    va_end(ap);
    (void)a4; (void)a5;

    switch (number) {
    case 98: /* SYS_futex (aarch64) */
        return emulate_futex((uint32_t*)(uintptr_t)a0, (int)a1, (uint32_t)a2,
                             (const struct timespec*)(uintptr_t)a3);
    case 113: /* SYS_clock_gettime (aarch64) */
        return clock_gettime((clockid_t)a0, (struct timespec*)(uintptr_t)a1);
    case 124: /* SYS_sched_yield (aarch64) */
        usleep(0);
        return 0;
    case 178: /* SYS_gettid (aarch64) */
        return (long)thread_get_id();
    case 278: /* SYS_getrandom (aarch64) */
        return (long)__musl_getrandom((void*)(uintptr_t)a0, (size_t)a1, (unsigned int)a2);
    case 291: /* SYS_statx (aarch64) — ENOSYS triggers std's stat/fstat fallback */
    case 439: /* SYS_faccessat2 */
    default:
        g_musl_errno = LINUX_ENOSYS;
        return -1;
    }
}

/* ============================================================================
 * 8. Pthreads (with unified TLS init on worker thread start)
 * ============================================================================ */
typedef struct {
    void* (*start)(void*);
    void* arg;
} musl_thread_trampoline_t;

static void* musl_thread_trampoline(void* p) {
    musl_thread_trampoline_t args = *(musl_thread_trampoline_t*)p;
    free(p);
    ewok_tls_init_current_thread();
    return args.start(args.arg);
}

int __musl_pthread_create(uintptr_t* thread, const void* attr,
                          void* (*start_routine)(void*), void* arg) {
    (void)attr;
    musl_thread_trampoline_t* t = (musl_thread_trampoline_t*)malloc(sizeof(*t));
    if (t == NULL) return LINUX_ENOMEM;
    t->start = start_routine;
    t->arg   = arg;
    pthread_t ewok_tid = 0;
    int rc = pthread_create(&ewok_tid, NULL, musl_thread_trampoline, t);
    if (rc != 0) {
        free(t);
        return ewok_to_linux_errno(rc);
    }
    if (thread != NULL) *thread = (uintptr_t)(intptr_t)ewok_tid;
    return 0;
}

int __musl_pthread_join(uintptr_t thread, void** retval) {
    return ewok_to_linux_errno(pthread_join((pthread_t)(intptr_t)thread, retval));
}

int __musl_pthread_detach(uintptr_t thread) {
    return ewok_to_linux_errno(pthread_detach((pthread_t)(intptr_t)thread));
}

uintptr_t __musl_pthread_self(void) {
    return (uintptr_t)(intptr_t)pthread_self();
}

static uintptr_t g_ewok_main_stack_base = 0;
static size_t    g_ewok_main_stack_size = 0;

void ewok_set_main_stack_bounds(void* base, size_t size) {
    g_ewok_main_stack_base = (uintptr_t)base;
    g_ewok_main_stack_size = size;
}

int __musl_pthread_attr_init(void* attr) {
    if (attr != NULL) memset(attr, 0, 56);
    return 0;
}

int __musl_pthread_attr_destroy(void* attr) { (void)attr; return 0; }
int __musl_pthread_attr_setstacksize(void* attr, size_t sz) { (void)attr; (void)sz; return 0; }
int __musl_pthread_attr_getstacksize(const void* attr, size_t* sz) {
    (void)attr;
    int local = 0;
    uintptr_t sp_approx = (uintptr_t)&local;
    if (sz != NULL) {
        if (g_ewok_main_stack_size != 0 &&
            sp_approx >= g_ewok_main_stack_base &&
            sp_approx < g_ewok_main_stack_base + g_ewok_main_stack_size) {
            *sz = g_ewok_main_stack_size;
        } else {
            *sz = 256u * 1024u;
        }
    }
    return 0;
}
int __musl_pthread_attr_getstack(const void* attr, void** addr, size_t* sz) {
    (void)attr;
    int local = 0;
    uintptr_t sp_approx = (uintptr_t)&local;
    if (g_ewok_main_stack_size != 0 &&
        sp_approx >= g_ewok_main_stack_base &&
        sp_approx < g_ewok_main_stack_base + g_ewok_main_stack_size) {
        if (addr != NULL) *addr = (void*)g_ewok_main_stack_base;
        if (sz != NULL)   *sz   = g_ewok_main_stack_size;
        return 0;
    }
    if (addr != NULL) *addr = (void*)(sp_approx & ~(uintptr_t)0x3FFFFu);
    if (sz != NULL) *sz = 256u * 1024u;
    return 0;
}
int __musl_pthread_attr_getguardsize(const void* attr, size_t* sz) {
    (void)attr;
    if (sz != NULL) *sz = 4096u;
    return 0;
}
int __musl_pthread_getattr_np(uintptr_t thread, void* attr) {
    (void)thread;
    return __musl_pthread_attr_init(attr);
}
int __musl_pthread_setname_np(uintptr_t thread, const char* name) {
    (void)thread; (void)name;
    return 0;
}

int __musl_pthread_mutex_init(void* m, const void* attr) {
    (void)attr;
    return ewok_to_linux_errno(pthread_mutex_init((pthread_mutex_t*)m, NULL));
}
int __musl_pthread_mutex_destroy(void* m) {
    return ewok_to_linux_errno(pthread_mutex_destroy((pthread_mutex_t*)m));
}
int __musl_pthread_mutex_lock(void* m) {
    return ewok_to_linux_errno(pthread_mutex_lock((pthread_mutex_t*)m));
}
int __musl_pthread_mutex_trylock(void* m) {
    return ewok_to_linux_errno(pthread_mutex_trylock((pthread_mutex_t*)m));
}
int __musl_pthread_mutex_unlock(void* m) {
    return ewok_to_linux_errno(pthread_mutex_unlock((pthread_mutex_t*)m));
}
int __musl_pthread_mutexattr_init(void* a) { (void)a; return 0; }
int __musl_pthread_mutexattr_destroy(void* a) { (void)a; return 0; }
int __musl_pthread_mutexattr_settype(void* a, int t) { (void)a; (void)t; return 0; }

int __musl_pthread_cond_init(void* c, const void* a) {
    (void)a;
    return ewok_to_linux_errno(pthread_cond_init((pthread_cond_t*)c, NULL));
}
int __musl_pthread_cond_destroy(void* c) {
    return ewok_to_linux_errno(pthread_cond_destroy((pthread_cond_t*)c));
}
int __musl_pthread_cond_wait(void* c, void* m) {
    return ewok_to_linux_errno(pthread_cond_wait((pthread_cond_t*)c, (pthread_mutex_t*)m));
}
int __musl_pthread_cond_timedwait(void* c, void* m, const struct timespec* ts) {
    return ewok_to_linux_errno(pthread_cond_timedwait((pthread_cond_t*)c, (pthread_mutex_t*)m, ts));
}
int __musl_pthread_cond_signal(void* c) {
    return ewok_to_linux_errno(pthread_cond_signal((pthread_cond_t*)c));
}
int __musl_pthread_cond_broadcast(void* c) {
    return ewok_to_linux_errno(pthread_cond_broadcast((pthread_cond_t*)c));
}
int __musl_pthread_condattr_init(void* a) { (void)a; return 0; }
int __musl_pthread_condattr_destroy(void* a) { (void)a; return 0; }
int __musl_pthread_condattr_setclock(void* a, clockid_t clk) { (void)a; (void)clk; return 0; }

int __musl_pthread_rwlock_rdlock(void* rw) {
    return ewok_to_linux_errno(pthread_rwlock_rdlock((pthread_rwlock_t*)rw));
}
int __musl_pthread_rwlock_tryrdlock(void* rw) {
    return ewok_to_linux_errno(pthread_rwlock_tryrdlock((pthread_rwlock_t*)rw));
}
int __musl_pthread_rwlock_wrlock(void* rw) {
    return ewok_to_linux_errno(pthread_rwlock_wrlock((pthread_rwlock_t*)rw));
}
int __musl_pthread_rwlock_trywrlock(void* rw) {
    return ewok_to_linux_errno(pthread_rwlock_trywrlock((pthread_rwlock_t*)rw));
}
int __musl_pthread_rwlock_unlock(void* rw) {
    return ewok_to_linux_errno(pthread_rwlock_unlock((pthread_rwlock_t*)rw));
}
int __musl_pthread_rwlock_destroy(void* rw) {
    return ewok_to_linux_errno(pthread_rwlock_destroy((pthread_rwlock_t*)rw));
}

int __musl_pthread_key_create(uint32_t* key, void (*dtor)(void*)) {
    pthread_key_t k = 0;
    int rc = pthread_key_create(&k, dtor);
    if (rc == 0 && key != NULL) *key = (uint32_t)k;
    return ewok_to_linux_errno(rc);
}
int __musl_pthread_key_delete(uint32_t key) {
    return ewok_to_linux_errno(pthread_key_delete((pthread_key_t)key));
}
void* __musl_pthread_getspecific(uint32_t key) {
    return pthread_getspecific((pthread_key_t)key);
}
int __musl_pthread_setspecific(uint32_t key, const void* val) {
    return ewok_to_linux_errno(pthread_setspecific((pthread_key_t)key, val));
}

/* ============================================================================
 * 9. Signals, sysconf, mmap, posix_memalign, path helpers, 64-bit aliases
 * ============================================================================ */
int __musl_sigaction(int signum, const void* act, void* oldact) {
    (void)signum; (void)act;
    if (oldact != NULL) memset(oldact, 0, 152);
    return 0;
}
int __musl_sigaltstack(const void* ss, void* old_ss) {
    (void)ss;
    if (old_ss != NULL) memset(old_ss, 0, 24);
    return 0;
}
void* __musl_signal(int signum, void* handler) {
    (void)signum; (void)handler;
    return NULL;
}

long __musl_sysconf(int name) {
    switch (name) {
    case 30: /* musl _SC_PAGESIZE */     return 4096;
    case 83: /* musl _SC_NPROCESSORS_CONF */
    case 84: /* musl _SC_NPROCESSORS_ONLN */ return 1;
    case 2:  /* musl _SC_CLK_TCK */      return 100;
    case 4:  /* musl _SC_OPEN_MAX */     return 256;
    case 75: /* musl _SC_GETPW_R_SIZE_MAX */ return 1024;
    default: return -1;
    }
}

void* __musl_mmap(void* addr, size_t len, int prot, int flags, int fd, off_t off) {
    /* Linux PROT_READ=1, PROT_WRITE=2, PROT_EXEC=4 match EwokOS.
     * Linux MAP_ANONYMOUS=0x20, MAP_PRIVATE=0x02. */
    int ewok_flags = 0;
    if (flags & 0x02) ewok_flags |= MAP_PRIVATE;
    if (flags & 0x01) ewok_flags |= MAP_SHARED;
    if (flags & 0x20) ewok_flags |= MAP_ANONYMOUS;
    if (flags & 0x10) ewok_flags |= MAP_FIXED;
    void* p = mmap(addr, len, prot, ewok_flags, fd, off);
    if (p == MAP_FAILED) set_musl_errno_from_ewok();
    return p;
}

int __musl_munmap(void* addr, size_t len) {
    int rc = munmap(addr, len);
    if (rc < 0) set_musl_errno_from_ewok();
    return rc;
}

int __musl_mprotect(void* addr, size_t len, int prot) {
    int rc = mprotect(addr, len, prot);
    if (rc < 0) set_musl_errno_from_ewok();
    return rc;
}

int __musl_madvise(void* addr, size_t len, int advice) {
    (void)addr; (void)len; (void)advice;
    return 0;
}

int __musl_posix_memalign(void** memptr, size_t alignment, size_t size) {
    if (memptr == NULL || alignment < sizeof(void*) || (alignment & (alignment - 1u)) != 0)
        return LINUX_EINVAL;
    void* p = memalign(alignment, size == 0 ? 1u : size);
    if (p == NULL) return LINUX_ENOMEM;
    *memptr = p;
    return 0;
}

char* __musl_realpath(const char* path, char* resolved) {
    if (path == NULL) { g_musl_errno = LINUX_EINVAL; return NULL; }
    char* out = resolved != NULL ? resolved : (char*)malloc(PATH_MAX);
    if (out == NULL) { g_musl_errno = LINUX_ENOMEM; return NULL; }
    struct stat st;
    if (stat(path, &st) != 0) {
        if (resolved == NULL) free(out);
        set_musl_errno_from_ewok();
        return NULL;
    }
    if (path[0] == '/') {
        strncpy(out, path, PATH_MAX - 1);
        out[PATH_MAX - 1] = '\0';
    } else {
        char cwd[PATH_MAX];
        if (getcwd(cwd, sizeof(cwd)) == NULL) strcpy(cwd, "/");
        snprintf(out, PATH_MAX, "%s/%s", strcmp(cwd, "/") == 0 ? "" : cwd, path);
    }
    return out;
}

char* __musl_getcwd(char* buf, size_t size) {
    char* r = getcwd(buf, size);
    if (r == NULL) set_musl_errno_from_ewok();
    return r;
}

ssize_t __musl_readlink(const char* path, char* buf, size_t bufsiz) {
    /* EwokOS VFS has no symlinks; return EINVAL (except /proc/self/exe). */
    if (path != NULL && strcmp(path, "/proc/self/exe") == 0 && buf != NULL && bufsiz > 0) {
        const char* exe = "/bin/nsh";
        size_t n = strlen(exe);
        if (n > bufsiz) n = bufsiz;
        memcpy(buf, exe, n);
        return (ssize_t)n;
    }
    g_musl_errno = LINUX_EINVAL;
    return -1;
}

int __musl_dl_iterate_phdr(int (*cb)(void*, size_t, void*), void* data) {
    (void)cb; (void)data;
    return 0;
}

unsigned long __musl_getauxval(unsigned long type) {
    if (type == 6UL /* AT_PAGESZ */) return 4096UL;
    return 0UL;
}

int __musl_prctl(int op, ...) { (void)op; return 0; }

int __musl_sched_yield(void) {
    usleep(0);
    return 0;
}

int __musl_sched_getaffinity(int pid, size_t cpusetsize, void* mask) {
    (void)pid;
    if (mask != NULL && cpusetsize > 0) {
        memset(mask, 0, cpusetsize);
        ((uint8_t*)mask)[0] = 1;
    }
    return 0;
}

ssize_t __musl_pread64(int fd, void* buf, size_t count, int64_t offset) {
    off_t cur = lseek(fd, 0, SEEK_CUR);
    if (cur < 0) { set_musl_errno_from_ewok(); return -1; }
    if (lseek(fd, (off_t)offset, SEEK_SET) < 0) { set_musl_errno_from_ewok(); return -1; }
    ssize_t n = read(fd, buf, count);
    if (n < 0) set_musl_errno_from_ewok();
    lseek(fd, cur, SEEK_SET);
    return n;
}

ssize_t __musl_pwrite64(int fd, const void* buf, size_t count, int64_t offset) {
    off_t cur = lseek(fd, 0, SEEK_CUR);
    if (cur < 0) { set_musl_errno_from_ewok(); return -1; }
    if (lseek(fd, (off_t)offset, SEEK_SET) < 0) { set_musl_errno_from_ewok(); return -1; }
    ssize_t n = write(fd, buf, count);
    if (n < 0) set_musl_errno_from_ewok();
    lseek(fd, cur, SEEK_SET);
    return n;
}

int64_t __musl_lseek64(int fd, int64_t offset, int whence) {
    off_t rc = lseek(fd, (off_t)offset, whence);
    if (rc < 0) set_musl_errno_from_ewok();
    return (int64_t)rc;
}

int __musl_ftruncate64(int fd, int64_t length) {
    int rc = ftruncate(fd, (off_t)length);
    if (rc < 0) set_musl_errno_from_ewok();
    return rc;
}

int __musl_truncate64(const char* path, int64_t length) {
    int rc = truncate(path, (off_t)length);
    if (rc < 0) set_musl_errno_from_ewok();
    return rc;
}

/* ============================================================================
 * 10. Minimal stubs for optional symbols referenced by libstd / musl crates
 * ============================================================================ */
int bcmp(const void* s1, const void* s2, size_t n) {
    return memcmp(s1, s2, n);
}

int __xpg_strerror_r(int errnum, char* buf, size_t buflen) {
    return __musl_strerror_r(errnum, buf, buflen);
}

/* QuickJS sizes its heap, GC threshold and memory limit from this; returning 0
 * made it count 8 bytes per allocation and almost never collect. The libc heap
 * keeps a mem_block_t right in front of each malloc() payload; anything else
 * (aligned allocations) fails the self-check and reports 0, "unknown". */
size_t malloc_usable_size(void* ptr) {
    if (ptr == NULL) return 0;
    const mem_block_t* b = (const mem_block_t*)((const char*)ptr - sizeof(mem_block_t));
    return (b->mem == (const char*)ptr && b->used) ? (size_t)b->size : 0;
}

int unlinkat(int dirfd, const char* pathname, int flags) {
    (void)dirfd;
    int rc = (flags & AT_REMOVEDIR) ? rmdir(pathname) : unlink(pathname);
    if (rc < 0) set_musl_errno_from_ewok();
    return rc;
}

int linkat(int olddirfd, const char* oldpath, int newdirfd, const char* newpath, int flags) {
    (void)olddirfd; (void)oldpath; (void)newdirfd; (void)newpath; (void)flags;
    g_musl_errno = LINUX_ENOSYS;
    return -1;
}

int futimens(int fd, const struct timespec times[2]) {
    (void)fd; (void)times;
    return 0;
}

int chroot(const char* path) {
    (void)path;
    g_musl_errno = LINUX_ENOSYS;
    return -1;
}

int waitid(int idtype, int id, void* infop, int options) {
    (void)idtype; (void)id; (void)infop; (void)options;
    g_musl_errno = LINUX_ENOSYS;
    return -1;
}

int posix_spawnattr_init(void* attr) { (void)attr; return 0; }
int posix_spawnattr_destroy(void* attr) { (void)attr; return 0; }
int posix_spawnattr_setflags(void* attr, short flags) { (void)attr; (void)flags; return 0; }
int posix_spawnattr_setpgroup(void* attr, int pgroup) { (void)attr; (void)pgroup; return 0; }
int posix_spawnattr_setsigdefault(void* attr, const void* set) { (void)attr; (void)set; return 0; }
int posix_spawn_file_actions_init(void* fa) { (void)fa; return 0; }
int posix_spawn_file_actions_destroy(void* fa) { (void)fa; return 0; }
int posix_spawn_file_actions_adddup2(void* fa, int fd, int newfd) {
    (void)fa; (void)fd; (void)newfd; return 0;
}
int posix_spawn_file_actions_addchdir_np(void* fa, const char* path) {
    (void)fa; (void)path; return LINUX_ENOSYS;
}
int posix_spawnp(int* pid, const char* file, const void* fa, const void* attr,
                 char* const argv[], char* const envp[]) {
    (void)pid; (void)file; (void)fa; (void)attr; (void)argv; (void)envp;
    return LINUX_ENOSYS;
}

int epoll_create1(int flags) { (void)flags; g_musl_errno = LINUX_ENOSYS; return -1; }
int epoll_ctl(int epfd, int op, int fd, void* ev) {
    (void)epfd; (void)op; (void)fd; (void)ev; g_musl_errno = LINUX_ENOSYS; return -1;
}
int epoll_wait(int epfd, void* evs, int maxevents, int timeout) {
    (void)epfd; (void)evs; (void)maxevents; (void)timeout; g_musl_errno = LINUX_ENOSYS; return -1;
}
int eventfd(unsigned int initval, int flags) {
    (void)initval; (void)flags; g_musl_errno = LINUX_ENOSYS; return -1;
}

void* dlsym(void* handle, const char* symbol) {
    (void)handle; (void)symbol;
    return NULL;
}

ssize_t readlinkat(int dirfd, const char* pathname, char* buf, size_t bufsiz) {
    (void)dirfd;
    return __musl_readlink(pathname, buf, bufsiz);
}

int __musl_mkdir(const char* pathname, mode_t mode) {
    int rc = mkdir(pathname, mode);
    if (rc < 0) set_musl_errno_from_ewok();
    return rc;
}

int __musl_rmdir(const char* pathname) {
    int rc = rmdir(pathname);
    if (rc < 0) set_musl_errno_from_ewok();
    return rc;
}

int __musl_unlink(const char* pathname) {
    int rc = unlink(pathname);
    if (rc < 0) set_musl_errno_from_ewok();
    return rc;
}

int __musl_rename(const char* oldpath, const char* newpath) {
    int rc = rename(oldpath, newpath);
    if (rc < 0) set_musl_errno_from_ewok();
    return rc;
}

int mkdirat(int dirfd, const char* pathname, mode_t mode) {
    (void)dirfd;
    return __musl_mkdir(pathname, mode);
}

int faccessat(int dirfd, const char* pathname, int mode, int flags) {
    (void)dirfd; (void)flags;
    int rc = access(pathname, mode);
    if (rc < 0) set_musl_errno_from_ewok();
    return rc;
}

int renameat(int olddirfd, const char* oldpath, int newdirfd, const char* newpath) {
    (void)olddirfd; (void)newdirfd;
    int rc = rename(oldpath, newpath);
    if (rc < 0) set_musl_errno_from_ewok();
    return rc;
}

/* 64-bit symbol aliases required by 1-to-1 objcopy --redefine-syms */
int __musl_open64(const char* p, int f, ...) __attribute__((alias("__musl_open")));
int __musl_openat64(int d, const char* p, int f, ...) __attribute__((alias("__musl_openat")));
int __musl_fcntl64(int fd, int cmd, ...) __attribute__((alias("__musl_fcntl")));
int __musl_stat64(const char* p, musl_stat_t* o) __attribute__((alias("__musl_stat")));
int __musl_fstat64(int fd, musl_stat_t* o) __attribute__((alias("__musl_fstat")));
int __musl_lstat64(const char* p, musl_stat_t* o) __attribute__((alias("__musl_lstat")));
int __musl_fstatat64(int d, const char* p, musl_stat_t* o, int f) __attribute__((alias("__musl_fstatat")));
musl_dirent_t* __musl_readdir64(void* d) __attribute__((alias("__musl_readdir")));
int __musl_readdir64_r(void* d, musl_dirent_t* e, musl_dirent_t** r) __attribute__((alias("__musl_readdir_r")));
void* __musl_mmap64(void* a, size_t l, int p, int f, int fd, off_t o) __attribute__((alias("__musl_mmap")));
