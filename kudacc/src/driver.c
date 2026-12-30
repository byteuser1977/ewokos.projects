/*
 * driver.c - kudacc: nvcc-compatible device compiler driver (M1).
 *
 * Pipeline (mirrors nvcc's phase design; backends are separate executables
 * because nvcompiler, adrenocompiler and v3dcompiler each define the pglc_*
 * contract):
 *
 *   .cu -> host cc -E -nostdinc (stub headers in ../include)
 *       -> kfe parse -> GLSL ES 3.10 + kmeta sidecar
 *       -> bin/kudacc-nv <sidecar> -o <cubin>   (sm_87 SASS -> cubin)
 *       -> bin/kudacc-qc <sidecar> -o <q8b>     (ir3 -> Adreno image)
 *       -> bin/kudacc-v3d <sidecar> -o <v3d>    (QPU -> v3d image)
 *       -> bin/kudacc-vk <sidecar> -o <kvk>     (Vulkan 1.1 SPIR-V -> kvk image)
 *       -> bin/kudacc-m4 <sidecar> -o <m4k>     (Apple9 AGX -> m4k image)
 *       -> kfatbin pack (default) / plain cubin (-cubin) / fatbin (-fatbin)
 *
 * M1 is device compilation only: -c / default host link mode is M2, -ptx is
 * declined (the NVIDIA path emits SASS directly, no PTX stage exists).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <stdint.h>
#include <errno.h>
#include <limits.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/stat.h>

#include "kfe/kfe.h"
#include "codegen/glsl.h"
#include "codegen/rv_c.h"
#include "kfatbin_pack.h"
#include "kfatbin.h"
#include "kcaps.h"

#define KUDACC_VERSION "0.1.0"
#define ARCH_NV 87
#define ARCH_QC 690
#define ARCH_V3D 71
#define ARCH_RV KUDA_ARCH_RV64
#define ARCH_VK KFATBIN_ARCH_VK
#define ARCH_M4 KFATBIN_ARCH_M4

enum mode { MODE_KFATBIN, MODE_CUBIN, MODE_FATBIN, MODE_RVK, MODE_E };

#define MAX_EXTRA 256

struct opts {
    const char *input;
    const char *output;
    const char *rv_target;
    const char *rv_march;
    int mode;
    int want_nv, want_qc, want_rv, want_v3d, want_amd, want_vk, want_m4, want_dgx, target_set;
    int nv_sm;
    int strict_fp32;
    int fast_math;
    const char *opt;
    int keep, verbose, dryrun, caps, hardware_profile;
    const char *expect;
    const char *std;
    const char *extra[MAX_EXTRA];   /* forwarded to cpp: -I/-D/-U/-Xcompiler */
    int nextra;
};

static void die(const char *fmt, ...)
{
    va_list ap;
    fprintf(stderr, "kudacc: error: ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    exit(1);
}

static void warn(const char *fmt, ...)
{
    va_list ap;
    fprintf(stderr, "kudacc: warning: ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
}

static void usage(FILE *out)
{
    fprintf(out,
"Usage: kudacc [options] <file.cu>\n"
"\n"
"Device compilation of the KUDA CUDA subset to per-target binaries.\n"
"Default output is a .kfatbin holding sm_87 (NVIDIA), adreno (Qualcomm) and\n"
"v3d (VideoCore VII) images; libkuda selects the entry matching the active\n"
"backend.\n"
"\n"
"Options:\n"
"  -o <file>            output path (default: input base + mode extension)\n"
"  -cubin               emit sm_87/sm_121a cubin only\n"
"  -fatbin              emit NVIDIA fatbin\n"
"  --rvk                emit RISC-V RV64+RVV .rvk image only\n"
"  --kfatbin            emit KUDA multi-arch container (default)\n"
"  -E                   preprocess only (like nvcc -E)\n"
"  --target <t>         qcom8gen3 | orin.nano | dgx.spark | raspi5 | riscv64 | spacemit.k3 | strix.halo | vulkan | apple.m4 | gpu | all\n"
"  --rv-march=<isa>     override RISC-V -march for kudacc-rv\n"
"  --caps               print backend capability declarations (JSON lines)\n"
"  --hardware-profile   print hardware resources and scheduling model (orin.nano|dgx.spark)\n"
"  --expect <file>      kernel manifest: per-target emit | decline:<feature>\n"
"  -arch=sm_87|sm_121a  accepted (native sm_87 / sm_121a backends)\n"
"  -gencode arch=compute_87,code=sm_87   accepted (sm_87 only)\n"
"  -I<dir> -D<def> -U<def>   forwarded to the preprocessor\n"
"  -std=c++11|14|17     preprocessor language mode\n"
"  -O0..3               accepted (fixed optimization pipeline in M1)\n"
"  -Xcompiler <opt>     forwarded to the preprocessor/host cc\n"
"  -keep                retain intermediates (.i/.kmeta/.glsl/.cubin/.q8b/.v3d)\n"
"  --trace-passes       trace per-kernel RV64 pass match/reject decisions\n"
"  -v / --dryrun        trace phases / print commands without running\n"
"  --version            print version\n"
"\n"
"M1 scope: extern \"C\" C-style CUDA kernels (no templates/WMMA/double).\n"
"-c, -ptx, -rdc=true, -use_fast_math and friends are declined.\n");
}

/* ---- small utilities ------------------------------------------------------ */

static void push_extra(struct opts *o, const char *s)
{
    if (o->nextra >= MAX_EXTRA) die("too many preprocessor options");
    o->extra[o->nextra++] = s;
}

static uint8_t *read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    uint8_t *buf;
    long n;
    if (!f) die("cannot read %s: %s", path, strerror(errno));
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) die("cannot size %s", path);
    buf = (uint8_t *)malloc((size_t)n + 1);
    if (!buf) die("out of memory");
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) die("short read: %s", path);
    buf[n] = 0;
    fclose(f);
    *size = (size_t)n;
    return buf;
}

static void write_file(const char *path, const void *data, size_t size)
{
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write %s: %s", path, strerror(errno));
    if (fwrite(data, 1, size, f) != size) die("short write: %s", path);
    fclose(f);
}

/* input base name without directory/extension */
static void base_name(const char *path, char *out, size_t outsz)
{
    const char *s = strrchr(path, '/');
    const char *dot;
    size_t n;
    s = s ? s + 1 : path;
    dot = strrchr(s, '.');
    n = dot ? (size_t)(dot - s) : strlen(s);
    if (n >= outsz) n = outsz - 1;
    memcpy(out, s, n);
    out[n] = 0;
}

/* directory of this executable (argv[0] path or PATH search) */
static const char *exe_dir(const char *argv0)
{
    static char dir[PATH_MAX];
    char path[PATH_MAX];
    const char *p;
    size_t n;

    if (strchr(argv0, '/')) {
        if (!realpath(argv0, path)) return NULL;
    } else {
        const char *env = getenv("PATH");
        char cand[PATH_MAX];
        const char *s;
        int found = 0;
        if (!env) return NULL;
        for (s = env; ; s = p + 1) {
            p = strchr(s, ':');
            n = p ? (size_t)(p - s) : strlen(s);
            if (n == 0) { cand[0] = '.'; cand[1] = 0; n = 1; }
            else { if (n >= sizeof cand - 16) n = sizeof cand - 16; memcpy(cand, s, n); cand[n] = 0; }
            snprintf(cand + strlen(cand), sizeof cand - strlen(cand), "/%s", argv0);
            if (access(cand, X_OK) == 0 && realpath(cand, path)) { found = 1; break; }
            if (!p) break;
        }
        if (!found) return NULL;
    }
    p = strrchr(path, '/');
    if (!p) return NULL;
    n = (size_t)(p - path);
    if (n == 0) n = 1;
    if (n >= sizeof dir) return NULL;
    memcpy(dir, path, n);
    dir[n] = 0;
    return dir;
}

/* print (and optionally run) a phase command; returns exit status, -1 spawn
 * failure, 0 for --dryrun */
static int run_cmd(char *const argv[], const struct opts *o)
{
    pid_t pid;
    int st, i;
    if (o->verbose || o->dryrun) {
        fprintf(stderr, "#$");
        for (i = 0; argv[i]; i++) fprintf(stderr, " %s", argv[i]);
        fprintf(stderr, "\n");
    }
    if (o->dryrun) return 0;
    pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        execvp(argv[0], argv);
        _exit(127);
    }
    if (waitpid(pid, &st, 0) < 0) return -1;
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

/* ---- argument parsing ------------------------------------------------------ */

static int in_list(const char *s, const char *const *list)
{
    int i;
    for (i = 0; list[i]; i++)
        if (!strcmp(s, list[i])) return 1;
    return 0;
}

/* flags nvcc accepts that do not change device semantics for our subset */
static const char *const benign_flags[] = {
    "-lineinfo", "-G", "--generate-line-info", "-w", "--disable-warnings",
    "-Wno-deprecated-gpu-targets", "-Wno-deprecated-declarations",
    "--expt-relaxed-constexpr", "--expt-extended-lambda",
    "-default-stream=legacy", "--default-stream=legacy", NULL
};
/* flags that consume a value we ignore */
static const char *const benign_val_flags[] = {
    "-Xptxas", "-Xcicc", "-Xnvlink", "-ccbin", "--compiler-bindir",
    "--threads", "-t", "--split-compile", NULL
};
/* semantics-changing or host-phase flags: hard error in M1 */
static const char *const declined_flags[] = {
    "-ptx", "-c", "-dc", "--device-c", "-dlto", "--device-link",
    "-rdc=true", "--relocatable-device-code=true", "-shared", "-lib",
    "-use_fast_math", "--use_fast_math", "--fmad=false", "-ftz=true",
    "-prec-div=false", "-prec-sqrt=false", NULL
};

static int parse_arch(const char *v)
{
    if (!strcmp(v, "sm_87") || !strcmp(v, "compute_87"))
        return 87;
    if (!strcmp(v, "sm_121a") || !strcmp(v, "compute_121a") ||
        !strcmp(v, "sm_121") || !strcmp(v, "compute_121"))
        return 121;
    die("unsupported architecture '%s' (supported: sm_87, sm_121a)", v);
    return 87;
}

static void parse_gencode(const char *v)
{
    if ((strstr(v, "compute_87") && strstr(v, "sm_87")) ||
        (strstr(v, "compute_121a") && strstr(v, "sm_121a")))
        return;
    die("unsupported -gencode '%s' (supported: compute_87/sm_87, "
        "compute_121a/sm_121a)", v);
}

static void parse_target(struct opts *o, const char *v)
{
    o->target_set = 1;
    o->want_amd = 0;
    o->want_vk = 0;
    o->want_dgx = 0;
    o->want_m4 = 0;
    if (!strcmp(v, "orin.nano")) {
        o->want_nv = 1; o->want_qc = 0; o->want_rv = 0; o->want_v3d = 0;
    } else if (!strcmp(v, "qcom8gen3")) {
        o->want_nv = 0; o->want_qc = 1; o->want_rv = 0; o->want_v3d = 0;
    } else if (!strcmp(v, "raspi5")) {
        o->want_nv = 0; o->want_qc = 0; o->want_rv = 0; o->want_v3d = 1;
    } else if (!strcmp(v, "riscv64")) {
        o->want_nv = 0; o->want_qc = 0; o->want_rv = 1; o->want_v3d = 0;
        o->rv_target = "riscv64";
    } else if (!strcmp(v, "spacemit.k3") || !strcmp(v, "k3")) {
        o->want_nv = 0; o->want_qc = 0; o->want_rv = 1; o->want_v3d = 0;
        o->rv_target = "spacemit.k3";
    } else if (!strcmp(v, "strix.halo") || !strcmp(v, "gfx1151")) {
        o->want_nv = 0; o->want_qc = 0; o->want_rv = 0; o->want_v3d = 0;
        o->want_amd = 1;
    } else if (!strcmp(v, "dgx.spark") || !strcmp(v, "dgx")) {
        o->want_nv = 1; o->want_qc = 0; o->want_rv = 0; o->want_v3d = 0;
        o->want_dgx = 1;
        o->nv_sm = 121;
    } else if (!strcmp(v, "vulkan")) {
        o->want_nv = 0; o->want_qc = 0; o->want_rv = 0; o->want_v3d = 0;
        o->want_vk = 1;
    } else if (!strcmp(v, "apple.m4") || !strcmp(v, "m4")) {
        o->want_nv = 0; o->want_qc = 0; o->want_rv = 0; o->want_v3d = 0;
        o->want_m4 = 1;
    } else if (!strcmp(v, "gpu")) {
        /* the two targets the coverage ledger has columns for; rv/v3d need a
         * cross-toolchain and are not ledger-checked, so keep them out */
        o->want_nv = 1; o->want_qc = 1; o->want_rv = 0; o->want_v3d = 0;
    } else if (!strcmp(v, "all")) {
        o->want_nv = 1; o->want_qc = 1; o->want_rv = 1; o->want_v3d = 1;
        o->rv_target = "spacemit.k3";
    } else {
        die("unknown --target '%s' (qcom8gen3 | orin.nano | dgx.spark | raspi5 | riscv64 | spacemit.k3 | strix.halo | vulkan | apple.m4 | gpu | all)", v);
    }
}

static void parse_args(int argc, char **argv, struct opts *o)
{
    int i;
    memset(o, 0, sizeof *o);
    o->mode = MODE_KFATBIN;
    o->want_nv = o->want_qc = 1;
    o->want_rv = 0;
    o->want_v3d = 0;
    o->want_amd = 0;
    o->want_vk = 0;
    o->want_dgx = 0;
    o->want_m4 = 0;
    o->nv_sm = 87;
    o->fast_math = 0;
    o->opt = NULL;
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *val;
        if (!strcmp(a, "--version")) {
            printf("kudacc %s (device compiler: kfe -> GLSL/rv_c -> "
                   "sm_87 cubin / Adreno / V3D v3d / RV64 rvk -> kfatbin)\n", KUDACC_VERSION);
            exit(0);
        }
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) { usage(stdout); exit(0); }
        if (!strcmp(a, "--caps")) { o->caps = 1; continue; }
        if (!strcmp(a, "--hardware-profile")) { o->hardware_profile = 1; continue; }
        if (!strncmp(a, "--expect", 8)) {
            val = a[8] == '=' ? a + 9 : (i + 1 < argc ? argv[++i] : NULL);
            if (!val) die("--expect needs a kernel manifest path");
            o->expect = val;
            continue;
        }
        if (!strcmp(a, "-v")) { o->verbose = 1; continue; }
        if (!strcmp(a, "--dryrun")) { o->dryrun = o->verbose = 1; continue; }
        if (!strcmp(a, "-keep")) { o->keep = 1; continue; }
        if (!strcmp(a, "-E")) { o->mode = MODE_E; continue; }
        if (!strcmp(a, "-cubin")) { o->mode = MODE_CUBIN; continue; }
        if (!strcmp(a, "-fatbin")) { o->mode = MODE_FATBIN; continue; }
        if (!strcmp(a, "--rvk") || !strcmp(a, "-rvk")) { o->mode = MODE_RVK; continue; }
        if (!strcmp(a, "--kfatbin")) { o->mode = MODE_KFATBIN; continue; }
        if (!strcmp(a, "--strict-fp32")) { o->strict_fp32 = 1; kudacc_rv_set_strict_fp32(1); continue; }
        if (!strcmp(a, "--fast-quant"))  { o->strict_fp32 = 0; kudacc_rv_set_strict_fp32(0); continue; }
        if (!strcmp(a, "--trace-passes")) { kudacc_rv_set_trace(1); continue; }
        if (!strncmp(a, "--rv-march=", 11)) { o->rv_march = a + 11; continue; }
        if (!strncmp(a, "-o", 2)) {
            o->output = a[2] ? a + 2 : (i + 1 < argc ? argv[++i] : NULL);
            if (!o->output) die("-o needs a path");
            continue;
        }
        if (a[0] == '-' && (a[1] == 'I' || a[1] == 'D' || a[1] == 'U')) {
            if (a[2]) push_extra(o, a);
            else {
                if (i + 1 >= argc) die("%s needs a value", a);
                push_extra(o, a);
                push_extra(o, argv[++i]);
            }
            continue;
        }
        if (!strncmp(a, "-O", 2) && a[2] >= '0' && a[2] <= '3' && !a[3]) {
            o->opt = a;
            continue;   /* accepted; M1 pipeline optimization is fixed */
        }
        if (!strcmp(a, "-use_fast_math") || !strcmp(a, "--use_fast_math")) {
            o->fast_math = 1;
            continue;
        }
        if (!strncmp(a, "-std=", 5)) {
            if (strcmp(a + 5, "c++11") && strcmp(a + 5, "c++14") &&
                strcmp(a + 5, "c++17"))
                die("unsupported -std '%s' (c++11/14/17)", a + 5);
            o->std = a;
            continue;
        }
        if (!strncmp(a, "-arch=", 6)) {
            o->nv_sm = parse_arch(a + 6);
            continue;
        }
        if (!strcmp(a, "-arch") || !strcmp(a, "--gpu-architecture")) {
            if (i + 1 >= argc) die("%s needs a value", a);
            o->nv_sm = parse_arch(argv[++i]);
            continue;
        }
        if (!strncmp(a, "--gpu-architecture=", 19)) {
            o->nv_sm = parse_arch(a + 19);
            continue;
        }
        if (!strncmp(a, "-gencode", 8)) {
            val = a[8] == '=' ? a + 9 : (i + 1 < argc ? argv[++i] : NULL);
            if (!val) die("-gencode needs arch=...,code=...");
            parse_gencode(val);
            continue;
        }
        if (!strncmp(a, "--target", 8)) {
            val = a[8] == '=' ? a + 9 : (i + 1 < argc ? argv[++i] : NULL);
            if (!val) die("--target needs qcom8gen3 | orin.nano | raspi5 | all");
            parse_target(o, val);
            continue;
        }
        if (!strcmp(a, "-Xcompiler") || !strcmp(a, "--compiler-options")) {
            if (i + 1 >= argc) die("%s needs a value", a);
            val = argv[++i];
            /* nvcc comma-separated option list */
            while (*val) {
                const char *c = strchr(val, ',');
                size_t n = c ? (size_t)(c - val) : strlen(val);
                char *tok = (char *)malloc(n + 1);
                if (!tok) die("out of memory");
                memcpy(tok, val, n);
                tok[n] = 0;
                push_extra(o, tok);
                if (!c) break;
                val = c + 1;
            }
            continue;
        }
        if (in_list(a, declined_flags))
            die("%s is not supported in M1 (device compilation only)", a);
        if (in_list(a, benign_flags)) {
            warn("ignoring %s (no effect on the M1 device pipeline)", a);
            continue;
        }
        if (in_list(a, benign_val_flags)) {
            warn("ignoring %s and its value", a);
            if (i + 1 < argc) i++;
            continue;
        }
        if (a[0] == '-') {
            warn("unknown option '%s' ignored", a);
            continue;
        }
        if (o->input) die("M1 supports one input file per invocation");
        o->input = a;
    }
    if (!o->input) {
        if (o->caps || o->hardware_profile) return;
        usage(stderr); exit(1);
    }
    if (o->nv_sm == 121) {
        if (o->target_set && !o->want_dgx)
            die("sm_121a requires --target dgx.spark");
        o->want_nv = 1;
        o->want_qc = 0;
        o->want_rv = 0;
        o->want_v3d = 0;
        o->want_vk = 0;
        o->want_amd = 0;
        o->want_m4 = 0;
        o->want_dgx = 1;
    }
    if (o->fast_math && !o->want_dgx)
        die("-use_fast_math is only supported with --target dgx.spark");
    if ((o->mode == MODE_CUBIN || o->mode == MODE_FATBIN) && !o->want_dgx) {
        if (o->target_set && !o->want_nv)
            die("-cubin/-fatbin require orin.nano (sm_87) or dgx.spark (sm_121a)");
        o->want_nv = 1;
        o->want_qc = 0;
        o->want_rv = 0;
        o->want_v3d = 0;
        o->want_vk = 0;
        o->want_m4 = 0;
    }
    if (o->mode == MODE_RVK) {
        if (o->target_set && !o->want_rv)
            die("--rvk requires the riscv64 / spacemit.k3 target");
        o->want_nv = 0;
        o->want_qc = 0;
        o->want_rv = 1;
        o->want_v3d = 0;
        o->want_vk = 0;
        o->want_m4 = 0;
    }
}

/* ---- phases ---------------------------------------------------------------- */

/* -keep: extract per-kernel .glsl from the sidecar for inspection */
static void keep_glsl(const uint8_t *sc, size_t n)
{
    struct kmeta_header h;
    struct kmeta_kernel r;
    const char *payload;
    unsigned i;
    char path[256];
    if (n < sizeof h) return;
    memcpy(&h, sc, sizeof h);
    payload = (const char *)sc + sizeof h + (size_t)h.kernel_count * sizeof r;
    for (i = 0; i < h.kernel_count; i++) {
        memcpy(&r, sc + sizeof h + (size_t)i * sizeof r, sizeof r);
        snprintf(path, sizeof path, "%s.glsl", r.name);
        write_file(path, payload + r.glsl_offset, r.glsl_bytes);
    }
}

/* One target's independent pipeline run: its own semantic AST, sidecar and
 * lowering.  kfe/codegen rewrite call nodes in place while hoisting, so a
 * shared AST would let one target's lowering leak into the other's. */
struct target_run {
    int         want;
    const char *name;       /* orin.nano | qcom8gen3 */
    const char *exe;
    char        sc_path[PATH_MAX];
    char        rep_path[PATH_MAX];
    char        img_path[PATH_MAX];
    kfe_program *prog;
    uint8_t    *sc;
    size_t      sc_n;
    struct kudacc_decline *declines;
    int         ndeclines;
    struct kcap_list rep;
    uint8_t    *img;
    size_t      img_n;
    unsigned    profile;    /* GLSL profile this target's frontend expects */
    int         fp64;       /* backend has native fp64: carry double, do not narrow */
    int         is_rv;      /* RISC-V: rv_c sidecar and a different backend argv */
    int         has_prmt;   /* backend lowers the prmt intrinsic */
    int         has_report; /* backend emits a --report capability list */
    char        pp_path[PATH_MAX];  /* this target's own preprocessed TU */
    uint8_t    *pp_src;     /* KUDACC_QC / KUDACC_VK are target-specific: the
                             * cooperative/warp bodies they gate use __shared__
                             * or warp shuffles that V3D declines, so each GPU
                             * target preprocesses on its own */
    size_t      pp_src_n;
};

/* ---- fail-closed coverage gate --------------------------------------------- */

#define MAX_EXPECT_KERNELS 512

static int sidecar_has(const uint8_t *sc, size_t sc_n, const char *name)
{
    struct kmeta_header h;
    unsigned i;
    if (sc_n < sizeof h) return 0;
    memcpy(&h, sc, sizeof h);
    for (i = 0; i < h.kernel_count; i++) {
        const struct kmeta_kernel *k = (const struct kmeta_kernel *)
            (sc + sizeof h + (size_t)i * sizeof *k);
        if (!strcmp(k->name, name)) return 1;
    }
    return 0;
}

/* Every __global__ in the TU must be accounted for on every requested target:
 * emitted, or declined for a reason the ledger registers.  The expected list
 * comes from an independent scan of the preprocessed text, never from the
 * sidecar, so a frontend skip or a codegen decline cannot hide a missing
 * kernel.  Any unaccounted kernel fails the whole compile before a container
 * is written. */
static void enforce_coverage(const struct opts *o, struct target_run *tr,
                             const uint8_t *rv_src)
{
    static char names[MAX_EXPECT_KERNELS][KCAP_NAME_MAX];
    static char tnames[MAX_EXPECT_KERNELS][KCAP_NAME_MAX];
    static unsigned char present[6][MAX_EXPECT_KERNELS];
    char err[512];
    struct kcap_manifest man;
    int n, i, t;
    uint32_t j;
    int nemit[6] = {0, 0, 0, 0, 0, 0};
    int ndecl[6] = {0, 0, 0, 0, 0, 0};
    int ndiv[6]  = {0, 0, 0, 0, 0, 0};

    /* Each GPU target preprocesses its own TU (KUDACC_QC gates the
     * cooperative bodies), so the kernel universe is the UNION of the
     * targets' TUs: a kernel macro-gated out of one target is a registered
     * decline:preprocess for it, never a silent drop. */
    memset(&man, 0, sizeof man);
    memset(present, 0, sizeof present);
    n = 0;
    for (t = 0; t < 6; t++) {
        int m, k;
        if (tr[t].is_rv || !tr[t].pp_src) continue;
        m = kcap_scan_kernels((const char *)tr[t].pp_src, tnames,
                              MAX_EXPECT_KERNELS);
        if (m < 0) die("more than %d __global__ kernels in one TU",
                       MAX_EXPECT_KERNELS);
        for (k = 0; k < m; k++) {
            for (i = 0; i < n; i++)
                if (!strcmp(names[i], tnames[k])) break;
            if (i == n) {
                if (n == MAX_EXPECT_KERNELS)
                    die("more than %d __global__ kernels in the TU union",
                        MAX_EXPECT_KERNELS);
                snprintf(names[n], KCAP_NAME_MAX, "%s", tnames[k]);
                n++;
            }
            present[t][i] = 1;
        }
    }
    if (n == 0 && rv_src)
        n = kcap_scan_kernels((const char *)rv_src, names, MAX_EXPECT_KERNELS);
    if (n < 0) die("more than %d __global__ kernels in one TU", MAX_EXPECT_KERNELS);
    if (n == 0) die("%s: no __global__ kernel in the preprocessed TU", o->input);
    if (o->expect && kcap_manifest_load(&man, o->expect, err, sizeof err))
        die("%s", err);

    for (j = 0; j < man.n; j++) {
        const struct kcap_expect *e = &man.e[j];
        int nv_gated = e->nv_state == KCAP_DECLINE && e->nv_feature == KCAP_PREPROCESS;
        int qc_gated = e->qc_state == KCAP_DECLINE && e->qc_feature == KCAP_PREPROCESS;
        if (nv_gated && qc_gated)
            die("%s: '%s' gated out of both targets", o->expect, e->name);
        for (i = 0; i < n; i++)
            if (!strcmp(e->name, names[i])) break;
        /* V3D/VK/M4 share NV preprocessing; RV only requires names common to both columns. */
        if (i == n && (((tr[0].want || tr[2].want || tr[4].want || tr[5].want) && !nv_gated) ||
                       (tr[1].want && !qc_gated) ||
                       (tr[3].want && !nv_gated && !qc_gated)))
            die("%s: ledger names '%s', not a __global__ kernel in this TU",
                o->expect, man.e[j].name);
    }

    for (i = 0; i < n; i++) {
        const char *name = names[i];
        const struct kcap_expect *e = kcap_manifest_find(&man, name);
        if (o->expect && !e)
            die("%s: kernel '%s' is not registered in %s",
                o->input, name, o->expect);
        for (t = 0; t < 6; t++) {
            struct target_run *r = &tr[t];
            const struct kudacc_decline *cd = NULL;
            const kfe_dropped *fd = NULL;
            const struct kcap_entry *got;
            int want, feat, in_sc;
            if (!r->want || !r->has_report) continue;
            if (!present[t][i]) {
                /* macro-gated out of this target's own preprocessed TU */
                if (!o->expect)
                    die("%s: kernel '%s' requested for %s but lost before the "
                        "backend (macro-gated out of the %s TU)",
                        o->input, name, r->name, r->name);
                if (!e || (t == 1 ? e->qc_state : e->nv_state) != KCAP_DECLINE ||
                    (t == 1 ? e->qc_feature : e->nv_feature) != KCAP_PREPROCESS)
                    die("%s: kernel '%s' is macro-gated out of the %s TU; "
                        "ledger must register decline:preprocess",
                        o->input, name, r->name);
                ndecl[t]++;
                continue;
            }
            in_sc = sidecar_has(r->sc, r->sc_n, name);
            want = e ? (t == 1 ? e->qc_state : e->nv_state) : KCAP_EMIT;
            feat = e ? (t == 1 ? e->qc_feature : e->nv_feature) : -1;
            if (want == KCAP_DECLINE && feat == KCAP_PREPROCESS)
                die("%s: '%s' present for %s but registered decline:preprocess",
                    o->expect, name, r->name);
            got = kcap_list_find(&r->rep, name);
            for (j = 0; j < (uint32_t)r->ndeclines; j++)
                if (!strcmp(r->declines[j].name, name)) { cd = &r->declines[j]; break; }
            for (j = 0; j < (uint32_t)r->prog->ndropped; j++)
                if (!strcmp(r->prog->dropped[j].name, name)) {
                    fd = &r->prog->dropped[j];
                    break;
                }
            if (want == KCAP_EMIT || want == KCAP_DIVERGE) {
                if (!in_sc) {
                    if (fd)
                        die("%s: kernel '%s' requested for %s but lost in the "
                            "frontend: %s", o->input, name, r->name, fd->reason);
                    if (cd)
                        die("%s: kernel '%s' requested for %s but declined by "
                            "codegen: %s", o->input, name, r->name, cd->reason);
                    die("%s: kernel '%s' requested for %s but lost before the "
                        "backend (frontend skip or codegen decline)",
                        o->input, name, r->name);
                }
                if (!got || got->state != KCAP_EMIT)
                    die("%s: kernel '%s' requested for %s but not emitted",
                        o->input, name, r->name);
                if (want == KCAP_EMIT) nemit[t]++; else ndiv[t]++;
            } else {
                if (got && got->state == KCAP_EMIT)
                    die("%s: ledger stale: '%s' emitted for %s but registered "
                        "decline:%s", o->input, name, r->name, kcap_feature_name(feat));
                if (got) {
                    if (got->feature != feat)
                        die("%s: '%s' declined for %s as %s, ledger says %s",
                            o->input, name, r->name, kcap_feature_name(got->feature),
                            kcap_feature_name(feat));
                } else if (cd) {
                    int af = kcap_feature_from_reason(cd->reason);
                    if (af < 0)
                        die("%s: '%s' codegen decline is unattributed: %s",
                            o->input, name, cd->reason);
                    if (af != feat)
                        die("%s: '%s' codegen decline is %s, ledger says %s",
                            o->input, name, kcap_feature_name(af),
                            kcap_feature_name(feat));
                } else if (fd) {
                    if (o->verbose)
                        fprintf(stderr, "# %s: %s: frontend drop: %s\n",
                                r->name, name, fd->reason);
                } else {
                    die("%s: '%s' reached the %s backend but has no outcome",
                        o->input, name, r->name);
                }
                ndecl[t]++;
            }
        }
    }

    for (t = 0; t < 6; t++) {
        struct target_run *r = &tr[t];
        if (!r->want || !r->has_report) continue;
        for (j = 0; j < r->rep.n; j++) {
            for (i = 0; i < n; i++)
                if (!strcmp(r->rep.e[j].name, names[i])) break;
            if (i == n || !present[t][i])
                die("%s backend reported '%s', not a __global__ kernel in this TU",
                    r->name, r->rep.e[j].name);
        }
        fprintf(stderr, "# coverage %s: %d emitted, %d divergent (not supported), "
                "%d registered declines, %d __global__ in TU union\n",
                r->name, nemit[t], ndiv[t], ndecl[t], n);
    }
    kcap_manifest_free(&man);
}


static void run_preprocess(const struct opts *o, const char *incdir,
                           const char *out_path, int define_rv, int define_qc,
                           int define_vk, int define_v3d, int define_m4)
{
    const char *av[MAX_EXTRA + 26];
    static char incflag[PATH_MAX + 4];
    int n = 0, j, st;
    struct opts run_o = *o;

    av[n++] = "cc";
    av[n++] = "-E";
    /* -C keeps comments: the frontend lexes them away, but scan_pragmas
     * reads launch-shaping pragmas (q8b_rows_per_group / v3d_grid_stride)
     * from the preprocessed text, so they must survive preprocessing. */
    av[n++] = "-C";
    av[n++] = "-nostdinc";
    av[n++] = "-x";
    av[n++] = "c++";
    av[n++] = "-D__CUDACC__";
    av[n++] = "-DKUDACC";
    /* ops sources gate their tensor-core (mma.sync) fast path on this.
     * KUDACC_TENSOR=1 opts into the IMMA lowering instead. */
    if (!getenv("KUDACC_TENSOR"))
        av[n++] = "-DKUDACC_PORTABLE";
    /* QC (Adreno) target: ops sources gate the workgroup-cooperative GEMV
     * (shared digit table + barrier reduction, the generate.c .comp form)
     * on this, instead of the one-thread-per-row scalar portable body. */
    if (define_qc)
        av[n++] = "-DKUDACC_QC";
    /* Distinguish the RV64+RVV/IME2 target from V3D-only portable workarounds
     * (e.g. V3D lacks warp shuffle / __shared__ and uses 212B Q6_K word-loads). */
    if (define_rv)
        av[n++] = "-DKUDACC_RV";
    /* Distinguish the Vulkan 1.1 SPIR-V target from V3D-only scalar portable
     * workarounds: Vulkan supports subgroup shuffles and workgroup __shared__,
     * while keeping KUDACC_PORTABLE defined to gate out NVIDIA mma.sync paths. */
    if (define_vk)
        av[n++] = "-DKUDACC_VK";
    /* V3D (raspi5) shares the portable macro set with orin.nano but has no
     * warp shuffle / __shared__ (the CSD CL subset declines them), so ops
     * sources gate scalar one-thread-per-row bodies on KUDACC_V3D to keep
     * the engine-contract kernel names emitted in the v3d image. */
    if (define_v3d)
        av[n++] = "-DKUDACC_V3D";
    /* Apple M4 (AGX Apple9) shares the V3D scalar portable macro set (no
     * warp shuffle / __shared__ in the compute subset) and adds KUDACC_M4
     * for target-specific gating. */
    if (define_m4)
        av[n++] = "-DKUDACC_M4";
    snprintf(incflag, sizeof incflag, "-I%s", incdir);
    av[n++] = incflag;
    for (j = 0; j < o->nextra; j++) av[n++] = o->extra[j];
    if (o->std) av[n++] = o->std;
    av[n++] = o->input;
    if (out_path) {
        av[n++] = "-o";
        av[n++] = out_path;
    }
    av[n] = NULL;
    /* --dryrun still preprocesses (read-only analysis) so the frontend
     * phases can run and the backend commands can be traced */
    run_o.dryrun = 0;
    st = run_cmd((char *const *)av, &run_o);
    if (st != 0) die("preprocessing failed (%s -E)", "cc");
}

static void run_preprocess_amd(const struct opts *o, const char *amdinc,
                               const char *out_path)
{
    const char *av[MAX_EXTRA + 32];
    int n = 0, j, st;
    struct opts run_o = *o;
    av[n++] = "cc";
    av[n++] = "-E";
    av[n++] = "-C";
    av[n++] = "-nostdinc";
    av[n++] = "-x"; av[n++] = "c++";
    av[n++] = "-D__CUDACC__";
    av[n++] = "-DKUDACC";
    av[n++] = "-DKUDACC_PORTABLE";
    av[n++] = "-DKUDACC_AMDGPU";
    av[n++] = "-I";
    av[n++] = amdinc;
    av[n++] = "-include";
    av[n++] = "amdgpu_shim.h";
    for (j = 0; j < o->nextra; j++) av[n++] = o->extra[j];
    if (o->std) av[n++] = o->std;
    av[n++] = o->input;
    if (out_path) { av[n++] = "-o"; av[n++] = out_path; }
    av[n] = NULL;
    run_o.dryrun = 0;
    st = run_cmd((char *const *)av, &run_o);
    if (st != 0) die("preprocessing failed (cc -E, amdgpu)");
}

int main(int argc, char **argv)
{
    struct opts o;
    const char *dir;
    char incdir[PATH_MAX], rvincdir[PATH_MAX + 16], kudasrc[PATH_MAX];
    char nvpath[PATH_MAX], qcpath[PATH_MAX], rvpath[PATH_MAX + 16];
    char v3dpath[PATH_MAX], vkpath[PATH_MAX], m4path[PATH_MAX];
    char work[PATH_MAX], base[128];
    char pp[PATH_MAX], rvpp[PATH_MAX];
    char defout[256];
    uint8_t *rv_src = NULL;
    size_t rv_src_n = 0;
    char err[512];
    int st, t, want_gpu = 0, has_rvpp = 0;
    struct target_run tr[6];

    parse_args(argc, argv, &o);

    dir = exe_dir(argv[0]);
    if (!dir) die("cannot locate kudacc executable directory");
    snprintf(incdir, sizeof incdir, "%s/../include", dir);
    snprintf(rvincdir, sizeof rvincdir, "%s/rv", incdir);
    snprintf(kudasrc, sizeof kudasrc, "%s/../../kuda/libs/kuda/src", dir);
    snprintf(nvpath, sizeof nvpath, "%s/kudacc-nv", dir);
    snprintf(qcpath, sizeof qcpath, "%s/kudacc-qc", dir);
    snprintf(rvpath, sizeof rvpath, "%s/kudacc-rv", dir);
    snprintf(v3dpath, sizeof v3dpath, "%s/kudacc-v3d", dir);
    snprintf(vkpath, sizeof vkpath, "%s/kudacc-vk", dir);
    snprintf(m4path, sizeof m4path, "%s/kudacc-m4", dir);

    if (o.hardware_profile) {
        if (!o.target_set || !o.want_nv || o.want_qc || o.want_rv || o.want_v3d || o.want_amd || o.want_vk || o.want_m4)
            die("--hardware-profile requires --target orin.nano or dgx.spark");
        if (o.caps) die("--caps and --hardware-profile are separate queries");
        const char *av[5];
        int an = 0;
        av[an++] = nvpath; av[an++] = "--hardware-profile";
        if (o.nv_sm == 121) { av[an++] = "--arch"; av[an++] = "sm_121a"; }
        av[an] = NULL;
        if (run_cmd((char *const *)av, &o) != 0)
            die("kudacc-nv --hardware-profile failed");
        return 0;
    }

    if (o.want_amd) {
        char amdinc[PATH_MAX], amdpp[PATH_MAX], amdout[PATH_MAX];
        const char *exe;
        int an = 0;
        const char *av[8];
        snprintf(amdinc, sizeof amdinc, "%s/../amdgpu/include", dir);
        exe = (o.want_nv || o.want_qc || o.want_rv || o.want_v3d || o.want_vk || o.want_m4)
                  ? "<amd-multi-unsupported>" : NULL;
        if (!exe) {
            const char *base_path = o.output;
            if (o.keep) snprintf(amdpp, sizeof amdpp, "%s.amd.i", o.input);
            else {
                char tdir[] = "/tmp/kudacc-amd.XXXXXX";
                if (!mkdtemp(tdir)) die("mkdtemp: %s", strerror(errno));
                base_name(o.input, amdout, sizeof amdout);
                snprintf(amdpp, sizeof amdpp, "%s/%s.i", tdir, amdout);
            }
            if (o.mode == MODE_E) {
                run_preprocess_amd(&o, amdinc, o.output);
                return 0;
            }
            run_preprocess_amd(&o, amdinc, amdpp);
            if (!base_path) {
                base_name(o.input, amdout, sizeof amdout);
                snprintf(amdout + strlen(amdout), sizeof amdout - strlen(amdout), ".gfx1151");
                base_path = amdout;
            }
            {
                char exep[PATH_MAX];
                snprintf(exep, sizeof exep, "%s/kudacc-amdgpu", dir);
                if (!o.dryrun && access(exep, X_OK) != 0)
                    die("backend %s not found (build it: make -C projects/kudacc)", exep);
                av[an++] = exep;
                av[an++] = amdpp;
                av[an++] = "-o"; av[an++] = base_path;
                if (o.verbose) av[an++] = "-v";
                if (o.keep) av[an++] = "-keep";
                av[an] = NULL;
                st = run_cmd((char *const *)av, &o);
                if (st != 0) die("%s failed (status %d)", exep, st);
            }
            if (!o.keep && !o.dryrun) unlink(amdpp);
            if (o.verbose) fprintf(stderr, "# output: %s\n", base_path);
            return 0;
        }
        die("--target strix.halo cannot be combined with other targets");
    }

    /* When --target was not explicitly set, also include RV64 / V3D if their
     * backends are built alongside kudacc. */
    if (!o.target_set && o.mode == MODE_KFATBIN && access(rvpath, X_OK) == 0)
        o.want_rv = 1;
    if (!o.target_set && o.mode == MODE_KFATBIN && access(v3dpath, X_OK) == 0)
        o.want_v3d = 1;
    if (!o.target_set && o.mode == MODE_KFATBIN && access(m4path, X_OK) == 0)
        o.want_m4 = 1;

    /* --caps: the backend declarations, one JSON object per line.  The driver
     * forwards them verbatim so the declaration stays single-source. */
    if (o.caps) {
        const char *av[5];
        av[1] = "--caps"; av[2] = NULL;
        if (o.want_nv) {
            av[0] = nvpath;
            if (o.nv_sm == 121) {
                av[1] = "--arch"; av[2] = "sm_121a";
                av[3] = "--caps"; av[4] = NULL;
            }
            if (run_cmd((char *const *)av, &o) != 0)
                die("kudacc-nv --caps failed");
            av[1] = "--caps"; av[2] = NULL;
        }
        if (o.want_qc) {
            av[0] = qcpath;
            if (run_cmd((char *const *)av, &o) != 0)
                die("kudacc-qc --caps failed");
        }
        if (o.want_vk) {
            av[0] = vkpath;
            if (run_cmd((char *const *)av, &o) != 0)
                die("kudacc-vk --caps failed");
        }
        return 0;
    }

    base_name(o.input, base, sizeof base);
    if (o.keep) snprintf(work, sizeof work, ".");
    else {
        snprintf(work, sizeof work, "/tmp/kudacc.XXXXXX");
        if (!mkdtemp(work)) die("mkdtemp: %s", strerror(errno));
    }
    snprintf(pp, sizeof pp, "%s/%s.i", work, base);
    snprintf(rvpp, sizeof rvpp, "%s/%s.rv.i", work, base);
    memset(tr, 0, sizeof tr);
    tr[0].want = o.want_nv;
    tr[0].name = o.nv_sm == 121 ? "dgx.spark" : "orin.nano";
    tr[0].exe = nvpath;
    /* Desktop 450 is the design target but unreachable here: the vendored
     * mesa never defines HAVE_OPENGL, so _mesa_is_desktop_gl_{core,compat}
     * compile to false and the frontend accepts ES versions only.  ES 3.20
     * is the highest profile it supports. */
    tr[0].profile = KMETA_GLSL_ES320;
    /* GA10B has DADD/DMUL/DFMA and the path is board-verified.  KUDACC_FP64=0
     * forces the old narrowing. */
    {
        const char *e = getenv("KUDACC_FP64");
        tr[0].fp64 = (e && e[0] == '0') ? 0 : 1;
    }
    tr[0].has_prmt = 1;
    tr[0].has_report = 1;
    tr[1].want = o.want_qc; tr[1].name = "qcom8gen3"; tr[1].exe = qcpath;
    tr[1].profile = KMETA_GLSL_ES320;
    tr[1].has_report = 1;
    tr[2].want = o.want_v3d; tr[2].name = "raspi5";   tr[2].exe = v3dpath;
    tr[2].profile = KMETA_GLSL_ES320;
    tr[3].want = o.want_rv; tr[3].name = o.rv_target ? o.rv_target : "riscv64";
    tr[3].exe = rvpath; tr[3].is_rv = 1;
    tr[3].profile = KMETA_GLSL_ES320;
    tr[4].want = o.want_vk; tr[4].name = "vulkan";    tr[4].exe = vkpath;
    tr[4].profile = KMETA_GLSL_ES320;
    tr[4].has_report = 1;
    tr[5].want = o.want_m4; tr[5].name = "apple.m4";  tr[5].exe = m4path;
    tr[5].profile = KMETA_GLSL_ES320;
    for (t = 0; t < 6; t++) {
        const char *tag = t == 0 ? "nv" : t == 1 ? "qc" : t == 2 ? "v3d" : t == 3 ? "rv" : t == 4 ? "vk" : "m4";
        const char *ext = t == 0 ? "cubin" : t == 1 ? "q8b" : t == 2 ? "v3d" : t == 3 ? "rvk" : t == 4 ? "kvk" : "m4k";
        if (t == 3)
            snprintf(tr[t].sc_path, sizeof tr[t].sc_path, "%s/%s.rvmeta",
                     work, base);
        else
            snprintf(tr[t].sc_path, sizeof tr[t].sc_path, "%s/%s.%s.kmeta",
                     work, base, tag);
        snprintf(tr[t].rep_path, sizeof tr[t].rep_path, "%s/%s.%sreport",
                 work, base, tag);
        snprintf(tr[t].img_path, sizeof tr[t].img_path, "%s/%s.%s",
                 work, base, ext);
        snprintf(tr[t].pp_path, sizeof tr[t].pp_path, "%s/%s.%s.i",
                 work, base, tag);
    }

    want_gpu = o.want_nv || o.want_qc || o.want_v3d || o.want_vk || o.want_m4;

    /* phase 1: preprocess with the freestanding stub headers.  KUDA_SIM is
     * deliberately NOT defined: kudacc always compiles the GPU/device branch. */
    if (o.mode == MODE_E) {
        run_preprocess(&o, incdir, o.output, o.want_rv && !want_gpu, o.want_qc,
                       o.want_vk, o.want_v3d || o.want_m4, o.want_m4);
        return 0;
    }

    /* phase 2 + 3a: each GPU target preprocesses its own TU without
     * KUDACC_RV.  KUDACC_QC, KUDACC_VK and KUDACC_V3D are target-specific:
     * the cooperative/warp bodies they gate use __shared__ or warp shuffles,
     * which the V3D CSD CL route declines, so sharing one preprocessed TU
     * would silently drop kernels (e.g. rmsnorm) that V3D otherwise compiles
     * from the scalar portable bodies. */
    if (want_gpu) {
        for (t = 0; t < 6; t++) {
            if (tr[t].is_rv || !tr[t].want) continue;
            run_preprocess(&o, incdir, tr[t].pp_path, 0, t == 1, t == 4,
                           t == 2 || t == 5, t == 5);
            tr[t].pp_src = read_file(tr[t].pp_path, &tr[t].pp_src_n);
        }
    }

    /* phase 2 + 3b: RV always preprocesses + parses its own TU (with
     * KUDACC_RV): the GLSL pass lowers device calls by rewriting the shared
     * AST in place, so the RV pipeline must never consume the GPU tree. */
    if (o.want_rv) {
        const char *rv_pp_path = want_gpu ? rvpp : pp;
        run_preprocess(&o, incdir, rv_pp_path, 1, 0, 0, 0, 0);
        if (want_gpu) has_rvpp = 1;
        rv_src = read_file(rv_pp_path, &rv_src_n);
    }

    /* phases 2-4, per target: each requested target gets its own parse,
     * semantic AST, sidecar and lowering, then its own backend run.  Nothing
     * is shared across targets, so a per-target profile or lowering decision
     * cannot leak into the other target's artifact. */
    for (t = 0; t < 6; t++) {
        struct target_run *r = &tr[t];
        char notes[4096];
        const char *av[24];
        const uint8_t *tsrc;
        if (!r->want) continue;

        tsrc = r->is_rv ? rv_src : r->pp_src;
        r->prog = kfe_parse((const char *)tsrc, err, sizeof err);
        if (!r->prog) die("%s: %s", o.input, err);
        if (r->prog->warnings)
            fprintf(stderr, "kudacc: %s: %s warnings (line numbers in "
                    "preprocessed TU):\n%s", o.input, r->name, r->prog->warnings);
        if (o.verbose)
            fprintf(stderr, "# kfe[%s]: %d functions parsed\n",
                    r->name, r->prog->nfuncs);

        if (r->is_rv) {
            char rvwarn[4096];
            rvwarn[0] = 0;
            kudacc_rv_set_target(o.rv_target ? o.rv_target : "riscv64");
            r->sc = kudacc_rv_sidecar(r->prog, &r->sc_n, err, sizeof err,
                                      rvwarn, sizeof rvwarn);
            if (!r->sc) die("%s: %s: %s", o.input, r->name, err);
            if (rvwarn[0])
                fprintf(stderr, "kudacc: %s: rv_c notices:\n%s", o.input, rvwarn);
            write_file(r->sc_path, r->sc, r->sc_n);
            goto backend;
        }
        kudacc_glsl_set_fp64(r->fp64);
        kudacc_glsl_set_prmt(r->has_prmt);
        kudacc_glsl_set_word_index(t != 0);
        r->sc = kudacc_glsl_sidecar_ex(r->prog, &r->sc_n, err, sizeof err,
                                       &r->declines, &r->ndeclines,
                                       notes, sizeof notes, r->profile);
        if (!r->sc) die("%s: %s: %s", o.input, r->name, err);
        {
            struct kmeta_header h;
            memcpy(&h, r->sc, sizeof h);
            if (h.kernel_count == 0)
                die("%s: %s: no compilable kernels", o.input, r->name);
            if (o.verbose)
                fprintf(stderr, "# codegen[%s]: %u kernels, %d declined, "
                        "%d frontend drops, %zu bytes sidecar\n",
                        r->name, h.kernel_count, r->ndeclines,
                        r->prog->ndropped, r->sc_n);
        }
        /* declared 64->32 narrowing: never silent, always attributable */
        if (notes[0])
            fprintf(stderr, "kudacc: %s: %s: declared width narrowing "
                    "(int64/fp64 not implemented):\n%s\n",
                    o.input, r->name, notes);
        /* every codegen decline is a capability gap: name it and its reason */
        {
            int di;
            for (di = 0; di < r->ndeclines; di++)
                fprintf(stderr, "kudacc: %s: %s: decline %s: %s\n",
                        o.input, r->name,
                        kcap_feature_name(kcap_feature_from_reason(
                            r->declines[di].reason)),
                        r->declines[di].reason);
        }
        write_file(r->sc_path, r->sc, r->sc_n);
        if (o.keep && !o.dryrun) keep_glsl(r->sc, r->sc_n);

backend:
        if (!o.dryrun && access(r->exe, X_OK) != 0)
            die("backend %s not found (build it: make -C projects/kudacc)", r->exe);
        {
            int an = 0;
            av[an++] = r->exe; av[an++] = r->sc_path;
            av[an++] = "-o";   av[an++] = r->img_path;
            if (r->is_rv) {
                av[an++] = "-I"; av[an++] = kudasrc;
                av[an++] = "-I"; av[an++] = rvincdir;
                if (o.rv_march) { av[an++] = "--march"; av[an++] = o.rv_march; }
                else if (kudacc_rv_default_march()) {
                    av[an++] = "--march"; av[an++] = kudacc_rv_default_march();
                }
                if (o.strict_fp32) av[an++] = "--strict-fp32";
                if (o.verbose) av[an++] = "-v";
                if (o.keep)    av[an++] = "-keep";
            } else {
                if (t == 0 && o.nv_sm == 121) {
                    av[an++] = "--arch"; av[an++] = "sm_121a";
                }
                if (r->has_report) {
                    av[an++] = "--report"; av[an++] = r->rep_path;
                }
            }
            av[an] = NULL;
        }
        st = run_cmd((char *const *)av, &o);
        if (st != 0) die("%s failed (status %d)", r->exe, st);
        if (!o.dryrun) {
            r->img = read_file(r->img_path, &r->img_n);
            if (r->has_report &&
                kcap_report_read(&r->rep, r->rep_path, err, sizeof err))
                die("%s", err);
        }
    }
    if (!o.dryrun)
        enforce_coverage(&o, tr, rv_src);

    /* phase 5: container + output */
    if (!o.output) {
        const char *ext = o.mode == MODE_CUBIN  ? ".cubin"  :
                          o.mode == MODE_FATBIN ? ".fatbin" :
                          o.mode == MODE_RVK    ? ".rvk"    : ".kfatbin";
        snprintf(defout, sizeof defout, "%s%s", base, ext);
        o.output = defout;
    }
    if (!o.dryrun) {
        if (o.mode == MODE_CUBIN) {
            write_file(o.output, tr[0].img, tr[0].img_n);
        } else if (o.mode == MODE_RVK) {
            write_file(o.output, tr[3].img, tr[3].img_n);
        } else if (o.mode == MODE_FATBIN) {
            size_t wn = 0;
            uint8_t *w = kudacc_fatbin_wrap(tr[0].img, tr[0].img_n,
                    o.nv_sm == 121 ? 121 : ARCH_NV, &wn);
            if (!w) die("fatbin wrap failed");
            write_file(o.output, w, wn);
            free(w);
        } else {
            struct kudacc_image images[6];
            size_t pn = 0;
            uint8_t *packed;
            int ni = 0;
            if (tr[0].img) {
                images[ni].arch = o.nv_sm == 121 ? 121 : ARCH_NV;
                images[ni].kind = KFATBIN_KIND_CUBIN;
                images[ni].data = tr[0].img;
                images[ni].size = tr[0].img_n;
                ni++;
            }
            if (tr[1].img) {
                images[ni].arch = ARCH_QC;
                images[ni].kind = KFATBIN_KIND_Q8B;
                images[ni].data = tr[1].img;
                images[ni].size = tr[1].img_n;
                ni++;
            }
            if (tr[3].img) {
                images[ni].arch = ARCH_RV;
                images[ni].kind = KFATBIN_KIND_RV64;
                images[ni].data = tr[3].img;
                images[ni].size = tr[3].img_n;
                ni++;
            }
            if (tr[2].img) {
                images[ni].arch = ARCH_V3D;
                images[ni].kind = KFATBIN_KIND_V3D;
                images[ni].data = tr[2].img;
                images[ni].size = tr[2].img_n;
                ni++;
            }
            if (tr[4].img) {
                images[ni].arch = ARCH_VK;
                images[ni].kind = KFATBIN_KIND_VK;
                images[ni].data = tr[4].img;
                images[ni].size = tr[4].img_n;
                ni++;
            }
            if (tr[5].img) {
                images[ni].arch = ARCH_M4;
                images[ni].kind = KFATBIN_KIND_M4;
                images[ni].data = tr[5].img;
                images[ni].size = tr[5].img_n;
                ni++;
            }
            packed = kudacc_kfatbin_pack(images, ni, &pn);
            if (!packed) die("kfatbin pack failed");
            write_file(o.output, packed, pn);
            free(packed);
        }
        if (o.verbose)
            fprintf(stderr, "# output: %s\n", o.output);
    }

    /* cleanup */
    if (!o.keep) {
        if (!want_gpu && o.want_rv) unlink(pp);
        if (has_rvpp) unlink(rvpp);
        for (t = 0; t < 6; t++) {
            if (!tr[t].want) continue;
            if (!tr[t].is_rv) unlink(tr[t].pp_path);
            unlink(tr[t].sc_path);
            unlink(tr[t].rep_path);
            if (tr[t].img) unlink(tr[t].img_path);
        }
        rmdir(work);
    } else if (o.keep && !o.dryrun && o.verbose) {
        fprintf(stderr, "# intermediates kept in %s\n", work);
    }
    free(rv_src);
    for (t = 0; t < 6; t++) {
        free(tr[t].pp_src);
        free(tr[t].sc);
        free(tr[t].img);
        free(tr[t].declines);
        kcap_list_free(&tr[t].rep);
        kfe_program_free(tr[t].prog);
    }
    return 0;
}