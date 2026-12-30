/*
 * llm - CLI for the generic libllm engine.
 *   llm <model.gguf> [options]           interactive chat (default mode)
 *   llm <model.gguf> -s [--port N]       OpenAI-compatible HTTP server
 *   llm --selftest <cubin-dir|file>
 *       synthetic tiny GGUF per architecture family (llama+freqs, mistral,
 *       qwen2+bias+untied head, qwen3 QK-norm, gemma, gemma2 softcaps+post
 *       norms, phi3 fused projections, qwen35 hybrid+MTP, qwen4exp wide
 *       hyper-connection residual + MoE), F32 and Q4_K/Q6_K mixes (qwen4exp
 *       also routed-expert variants of every i-quant type):
 *       logits vs double reference + incremental KV vs batch recompute.
 *   llm --gen <model.gguf> [options]     one-shot chat-template generation
 *   llm --raw <model.gguf> --prompt ...  raw completion (BOS per policy)
 * options: --cubin path --prompt text --system text --turn --tokens N
 *          --ctx N --prof --temp F --top-p F --top-k N --seed N --stop S
 *          --port N (with -s)
 */
#include <llm.h>
#include "fp16.h"
#include "kernels.h"
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"   /* dim3 globals: drive the sim twins directly */
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <inttypes.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/time.h>
#include <ewoksys/vfs.h>
#include <ewoksys/vfsc.h>

/* EwokOS consoles neither echo nor guarantee blocking reads: read(2) can
 * return 0 transiently and -1 with errno 0, so fgets() would take both as EOF
 * and the typed characters would never appear.  Read one byte at a time, echo
 * it, and treat only a device close/error as end of input - the same rule
 * shell/gets.c and login use. */
static int console_getline(char *buf, size_t cap)
{
    size_t n = 0;
    while (n + 1 < cap) {
        char c;
        errno = 0;
        int i = read(0, &c, 1);
        if (i == 0) {
            uint32_t ev = vfs_get_poll_events(0);
            if (ev == 0 || (ev & (VFS_EVT_CLOSE | VFS_EVT_NVAL | VFS_EVT_ERR)) != 0)
                return -1;
            usleep(10000);
            continue;
        }
        if (i < 0) {
            if (errno == EAGAIN || errno == EINTR || errno == 0) {
                usleep(10000);
                continue;
            }
            return -1;
        }
        if (c == '\r' || c == '\n') {
            (void)!write(1, "\n", 1);
            buf[n] = 0;
            return (int)n;
        }
        if (c == 8 || c == 127) {
            if (n > 0) {
                n--;
                (void)!write(1, "\b \b", 3);
            }
            continue;
        }
        if ((unsigned char)c < 32)
            continue;
        buf[n++] = c;
        (void)!write(1, &c, 1);
    }
    buf[n] = 0;
    return (int)n;
}

static int n_pass, n_fail;

static void report(const char *label, double diff, double tol)
{
    int ok = diff <= tol;
    printf("  [%s] %-34s max_diff=%.3e (tol %.1e)\n",
           ok ? "PASS" : "FAIL", label, diff, tol);
    if (ok) n_pass++; else n_fail++;
}

static void ocheck(const char *label, int ok)
{
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", label);
    if (ok) n_pass++; else n_fail++;
}

/* ---------------- synthetic tiny GGUF per arch family ---------------- */

static uint32_t lcg = 777;
static float frand(void)
{
    lcg = lcg * 1664525u + 1013904223u;
    return (float)(lcg >> 8) / 16777216.0f - 0.5f;
}

/* EwokOS stdio is unbuffered: fwrite() is one write() whose short count is
 * dropped and ferror() is always 0, so a VFS-level write fault leaves a file
 * with the right size and silently missing content (seen on the 8gen3 board:
 * a q4e i-quant fixture kept its exact length while its header was replaced
 * by the external shard's bytes).  Every byte written here goes through
 * wr_all(), which loops until the block is out and latches a failure in
 * wr_err; writers that must not hand back a broken model (syn4e_write) check
 * it and read the file back before reporting success. */
static int wr_err;
static uint8_t *wr_cap;          /* optional image of the bytes being written */
static size_t wr_cap_cap, wr_cap_len;

static void wr_all(FILE *f, const void *p, size_t n)
{
    const uint8_t *q = (const uint8_t *)p;
    size_t left = n;

    if (wr_cap) {
        if (wr_cap_len + n > wr_cap_cap)
            wr_err = 1;          /* header larger than the capture bound */
        else
            memcpy(wr_cap + wr_cap_len, p, n);
        wr_cap_len += n;
    }
    while (left) {
        size_t got = fwrite(q, 1, left, f);
        if (got == 0) {
            wr_err = 1;
            return;
        }
        q += got;
        left -= got;
    }
}

static void wr_u32(FILE *f, uint32_t v) { wr_all(f, &v, 4); }
static void wr_u64(FILE *f, uint64_t v) { wr_all(f, &v, 8); }
static void wr_str(FILE *f, const char *s)
{
    uint64_t len = strlen(s);
    wr_u64(f, len);
    wr_all(f, s, (size_t)len);
}

/* n zero bytes in one write instead of n fputc() calls */
static void wr_pad0(FILE *f, size_t n)
{
    static const uint8_t z[64] = { 0 };
    while (n) {
        size_t k = n > sizeof z ? sizeof z : n;
        wr_all(f, z, k);
        n -= k;
    }
}

enum { T_SEQ = 8, T_PROMPT = 3, T_LONG = 100 };
/* synthetic model shape; --synth overrides these from the environment so a
 * mid-size model can be generated for end-to-end runs */
static int T_E = 256, T_L = 2, T_KV = 2, T_HD = 64, T_FF = 512, T_V = 256;
/* query heads and context of the model being written (the long-sequence
 * check widens both) */
static int T_H = 4, T_CTX = T_SEQ;
#define T_QD (T_H * T_HD)
#define T_KD (T_KV * T_HD)
#define T_MAXNT (4 + 64 * 16)   /* fixed bound: up to 64 layers */

typedef struct {
    const char *arch;
    int freqs;      /* rope_freqs.weight tensor (interleaved scaling) */
    int qk_norm;
    int bias;
    int fused;      /* fused attn_qkv + ffn gate_up */
    int gemma;      /* (1+w) norms + embd*sqrt(E) */
    int post;       /* post-attention / post-ffn norms */
    int softcap;    /* 1: final only, 2: final + attention */
    int window;     /* sliding window KV (0: absent) */
    int untied;     /* separate output.weight */
} fam_def;

static const fam_def fams[] = {
    { "llama",   1, 0, 0, 0, 0, 0, 0, 0, 0 },
    { "mistral", 0, 0, 0, 0, 0, 0, 0, 8, 0 },
    { "qwen2",   0, 0, 1, 0, 0, 0, 0, 0, 1 },
    { "qwen3",   0, 1, 0, 0, 0, 0, 0, 0, 0 },
    { "gemma",   0, 0, 0, 0, 1, 0, 1, 0, 0 },
    { "gemma2",  0, 0, 0, 0, 1, 1, 2, 0, 0 },
    { "phi3",    0, 0, 0, 1, 0, 0, 0, 0, 0 },
};
#define N_FAM ((int)(sizeof(fams) / sizeof(fams[0])))

typedef struct {
    const char *name;
    uint32_t type;
    uint64_t d0, d1, d2;
    int nd;
} tsyn;

static int syn_tensors(const fam_def *fd, tsyn *out, int quantized)
{
    int n = 0;
    static char names[64][16][48];   /* fixed bound: up to 64 layers */
#define ADD(nm, t, ndims, a, b) do { out[n].name = nm; out[n].type = t; \
    out[n].nd = ndims; out[n].d0 = a; out[n].d1 = b; n++; } while (0)
    ADD("token_embd.weight", quantized ? GGML_TYPE_Q6_K : GGML_TYPE_F32,
        2, T_E, T_V);
    ADD("output_norm.weight", GGML_TYPE_F32, 1, T_E, 0);
    if (fd->untied)
        ADD("output.weight", quantized ? GGML_TYPE_Q4_K : GGML_TYPE_F32,
            2, T_E, T_V);
    if (fd->freqs)
        ADD("rope_freqs.weight", GGML_TYPE_F32, 1, T_HD / 2, 0);
    uint32_t qt = quantized ? GGML_TYPE_Q4_K : GGML_TYPE_F32;
    uint32_t qt2 = quantized ? GGML_TYPE_Q6_K : GGML_TYPE_F32;
    for (int l = 0; l < T_L; l++) {
        int k = 0;
#define NM(suf) (snprintf(names[l][k], sizeof(names[l][k]), \
                          "blk.%d.%s", l, suf), names[l][k])
        ADD(NM("attn_norm.weight"), GGML_TYPE_F32, 1, T_E, 0); k++;
        if (fd->fused) {
            ADD(NM("attn_qkv.weight"), qt, 2, T_E, T_QD + 2 * T_KD); k++;
        } else {
            ADD(NM("attn_q.weight"), qt, 2, T_E, T_QD); k++;
            ADD(NM("attn_k.weight"), (fd->freqs || fd->window) ? qt : qt2,
                2, T_E, T_KD); k++;
            ADD(NM("attn_v.weight"), fd->freqs ? qt2 : qt, 2, T_E, T_KD); k++;
        }
        ADD(NM("attn_output.weight"), qt, 2, T_QD, T_E); k++;
        if (fd->bias) {
            ADD(NM("attn_q.bias"), GGML_TYPE_F32, 1, T_QD, 0); k++;
            ADD(NM("attn_k.bias"), GGML_TYPE_F32, 1, T_KD, 0); k++;
            ADD(NM("attn_v.bias"), GGML_TYPE_F32, 1, T_KD, 0); k++;
        }
        if (fd->qk_norm) {
            ADD(NM("attn_q_norm.weight"), GGML_TYPE_F32, 1, T_HD, 0); k++;
            ADD(NM("attn_k_norm.weight"), GGML_TYPE_F32, 1, T_HD, 0); k++;
        }
        ADD(NM("ffn_norm.weight"), GGML_TYPE_F32, 1, T_E, 0); k++;
        if (fd->fused) {
            ADD(NM("ffn_up.weight"), qt2, 2, T_E, 2 * T_FF); k++;
        } else {
            ADD(NM("ffn_gate.weight"), qt, 2, T_E, T_FF); k++;
            ADD(NM("ffn_up.weight"), qt2, 2, T_E, T_FF); k++;
        }
        ADD(NM("ffn_down.weight"), qt, 2, T_FF, T_E); k++;
        if (fd->post) {
            ADD(NM("attn_post_norm.weight"), GGML_TYPE_F32, 1, T_E, 0); k++;
            ADD(NM("ffn_post_norm.weight"), GGML_TYPE_F32, 1, T_E, 0); k++;
        }
#undef NM
    }
#undef ADD
    return n;
}

typedef struct { const char *k; int type; uint32_t u; float f; const char *s; } kv_ent;

static int syn_write(const fam_def *fd, const char *path, int quantized)
{
    tsyn ts[T_MAXNT];
    int nt = syn_tensors(fd, ts, quantized);
    kv_ent kvs[24];
    int nk = 0;
#define KVS(kk, ss) do { kvs[nk].k = kk; kvs[nk].type = GGUF_TYPE_STRING; \
    kvs[nk].s = ss; nk++; } while (0)
#define KVU(kk, uu) do { kvs[nk].k = kk; kvs[nk].type = GGUF_TYPE_UINT32; \
    kvs[nk].u = uu; nk++; } while (0)
#define KVF(kk, ff) do { kvs[nk].k = kk; kvs[nk].type = GGUF_TYPE_FLOAT32; \
    kvs[nk].f = ff; nk++; } while (0)
    KVS("general.architecture", fd->arch);
    KVS("general.name", "synthetic");
    static char kbuf[16][96];
    int kb = 0;
#define KVU_A(suf, uu) do { snprintf(kbuf[kb], 96, "%s.%s", fd->arch, suf); \
    KVU(kbuf[kb], uu); kb++; } while (0)
#define KVF_A(suf, ff) do { snprintf(kbuf[kb], 96, "%s.%s", fd->arch, suf); \
    KVF(kbuf[kb], ff); kb++; } while (0)
    KVU_A("block_count", T_L);
    KVU_A("context_length", (uint32_t)T_CTX);
    KVU_A("embedding_length", T_E);
    KVU_A("feed_forward_length", T_FF);
    KVU_A("attention.head_count", (uint32_t)T_H);
    KVU_A("attention.head_count_kv", T_KV);
    KVU_A("attention.key_length", T_HD);
    KVF_A("rope.freq_base", 10000.0f);
    KVF_A("attention.layer_norm_rms_epsilon", 1e-5f);
    if (fd->window)
        KVU_A("attention.sliding_window", (uint32_t)fd->window);
    if (fd->softcap == 2) {
        KVF_A("attention.query_pre_attn_scalar", 128.0f);
        KVF_A("attn_logit_softcapping", 50.0f);
    }
    if (fd->softcap)
        KVF_A("final_logit_softcapping", 30.0f);
#undef AK
    FILE *f = fopen(path, "wb");
    if (!f)
        return 0;
    wr_u32(f, GGUF_MAGIC);
    wr_u32(f, 3);
    wr_u64(f, (uint64_t)nt);
    wr_u64(f, (uint64_t)nk);
    for (int i = 0; i < nk; i++) {
        wr_str(f, kvs[i].k);
        wr_u32(f, (uint32_t)kvs[i].type);
        if (kvs[i].type == GGUF_TYPE_STRING)
            wr_str(f, kvs[i].s);
        else if (kvs[i].type == GGUF_TYPE_UINT32)
            wr_u32(f, kvs[i].u);
        else
            wr_all(f, &kvs[i].f, 4);
    }
    uint64_t off = 0;
    uint64_t offs[T_MAXNT];
    for (int i = 0; i < nt; i++) {
        offs[i] = off;
        uint64_t ne = ts[i].d0 * (ts[i].nd > 1 ? ts[i].d1 : 1);
        uint64_t nb = ne / ggml_block_size(ts[i].type) *
                      ggml_type_size(ts[i].type);
        off += (nb + 31) & ~(uint64_t)31;
    }
    for (int i = 0; i < nt; i++) {
        wr_str(f, ts[i].name);
        wr_u32(f, (uint32_t)ts[i].nd);
        wr_u64(f, ts[i].d0);
        if (ts[i].nd > 1)
            wr_u64(f, ts[i].d1);
        wr_u32(f, ts[i].type);
        wr_u64(f, offs[i]);
    }
    long pos = ftell(f);
    wr_pad0(f, (size_t)((32 - (pos % 32)) % 32));
    for (int i = 0; i < nt; i++) {
        uint64_t ne = ts[i].d0 * (ts[i].nd > 1 ? ts[i].d1 : 1);
        uint32_t bs = ggml_block_size(ts[i].type);
        uint32_t tsz = ggml_type_size(ts[i].type);
        uint64_t nb = ne / bs * tsz;
        uint8_t *buf = calloc(1, (size_t)nb);
        if (ts[i].type == GGML_TYPE_F32) {
            float *fp = (float *)buf;
            int is_norm = strstr(ts[i].name, "_norm.weight") != NULL;
            int is_freqs = strstr(ts[i].name, "rope_freqs") != NULL;
            int is_bias = strstr(ts[i].name, ".bias") != NULL;
            for (uint64_t k = 0; k < ne; k++) {
                if (is_freqs)
                    fp[k] = 1.0f + (float)(k % 8) * 0.5f;
                else if (is_norm)
                    /* gemma stores (gamma - 1); the engine folds +1 */
                    fp[k] = (fd->gemma ? 0.0f : 1.0f) + frand() * 0.2f;
                else if (is_bias)
                    fp[k] = frand() * 0.05f;
                else
                    fp[k] = frand() * 0.1f;
            }
        } else {
            for (uint64_t b = 0; b < ne / bs; b++) {
                uint8_t *blk = buf + b * tsz;
                if (ts[i].type == GGML_TYPE_Q4_K) {
                    uint16_t d = f2h(0.002f + frand() * 0.006f);
                    uint16_t dm = f2h(0.001f + frand() * 0.003f);
                    memcpy(blk, &d, 2);
                    memcpy(blk + 2, &dm, 2);
                    for (int j = 4; j < 144; j++)
                        blk[j] = (uint8_t)(lcg >> 16);
                } else {
                    for (int j = 0; j < 192; j++)
                        blk[j] = (uint8_t)(lcg >> 16);
                    for (int j = 0; j < 16; j++)
                        blk[192 + j] = (uint8_t)(int8_t)((lcg >> 16) % 15 - 7);
                    uint16_t d = f2h(0.001f + frand() * 0.004f);
                    memcpy(blk + 208, &d, 2);
                }
            }
        }
        wr_all(f, buf, (size_t)nb);
        free(buf);
        uint64_t pad = ((nb + 31) & ~(uint64_t)31) - nb;
        wr_pad0(f, (size_t)pad);
    }
    fclose(f);
    return wr_err ? 0 : 1;
}

static void k4_u(FILE *f, const char *key, uint32_t v)
{
    wr_str(f, key); wr_u32(f, GGUF_TYPE_UINT32); wr_u32(f, v);
}
static void k4_f(FILE *f, const char *key, float v)
{
    wr_str(f, key); wr_u32(f, GGUF_TYPE_FLOAT32); wr_all(f, &v, 4);
}
static void k4_s(FILE *f, const char *key, const char *v)
{
    wr_str(f, key); wr_u32(f, GGUF_TYPE_STRING); wr_str(f, v);
}

static int syn4_write(const char *path, int quantized)
{
    enum { L = 8, E = 256, P = 64, LP = L * P, FF = 512,
           NH = 2, NKV = 2, GHD = 256, SHD = 128, PROD = 4 };
    int V = 256;
    const char *vs = getenv("SYN4_V");
    if (vs)
        V = atoi(vs);
    if (V <= 106)
        return 0;
    tsyn ts[4 + L * 17];
    int nt = 0;
    static char names[L][17][48];
#define ADD(nm, t, ndims, a, b) do { ts[nt].name = nm; ts[nt].type = t; \
    ts[nt].nd = ndims; ts[nt].d0 = a; ts[nt].d1 = b; nt++; } while (0)
    ADD("token_embd.weight", quantized ? GGML_TYPE_Q4_K : GGML_TYPE_F32, 2, E, V);
    ADD("output_norm.weight", GGML_TYPE_F32, 1, E, 0);
    ADD("per_layer_token_embd.weight", GGML_TYPE_Q5_K, 2, LP, V);
    ADD("per_layer_model_proj.weight", GGML_TYPE_BF16, 2, E, LP);
    ADD("per_layer_proj_norm.weight", GGML_TYPE_F32, 1, P, 0);
    ADD("rope_freqs.weight", GGML_TYPE_F32, 1, GHD / 2, 0);
    for (int l = 0; l < L; l++) {
        int global = l == 3 || l == 7;
        int hd = global ? GHD : SHD, qd = NH * hd, kd = NKV * hd;
        int k = 0;
#define NM(suf) (snprintf(names[l][k], sizeof(names[l][k]), \
                          "blk.%d.%s", l, suf), names[l][k])
        uint32_t qt = quantized ? GGML_TYPE_Q4_K : GGML_TYPE_F32;
        uint32_t qt2 = quantized ? GGML_TYPE_Q6_K : GGML_TYPE_F32;
        ADD(NM("attn_norm.weight"), GGML_TYPE_F32, 1, E, 0); k++;
        ADD(NM("attn_q.weight"), qt, 2, E, qd); k++;
        ADD(NM("attn_q_norm.weight"), GGML_TYPE_F32, 1, hd, 0); k++;
        ADD(NM("attn_output.weight"), qt, 2, qd, E); k++;
        if (l < PROD) {
            ADD(NM("attn_k.weight"), qt, 2, E, kd); k++;
            ADD(NM("attn_k_norm.weight"), GGML_TYPE_F32, 1, hd, 0); k++;
            ADD(NM("attn_v.weight"), qt2, 2, E, kd); k++;
        }
        ADD(NM("post_attention_norm.weight"), GGML_TYPE_F32, 1, E, 0); k++;
        ADD(NM("ffn_norm.weight"), GGML_TYPE_F32, 1, E, 0); k++;
        ADD(NM("ffn_gate.weight"), qt, 2, E, FF); k++;
        ADD(NM("ffn_up.weight"), qt2, 2, E, FF); k++;
        ADD(NM("ffn_down.weight"), qt, 2, FF, E); k++;
        ADD(NM("post_ffw_norm.weight"), GGML_TYPE_F32, 1, E, 0); k++;
        ADD(NM("inp_gate.weight"), GGML_TYPE_F32, 2, E, P); k++;
        ADD(NM("proj.weight"), GGML_TYPE_F32, 2, P, E); k++;
        ADD(NM("post_norm.weight"), GGML_TYPE_F32, 1, E, 0); k++;
        ADD(NM("layer_output_scale.weight"), GGML_TYPE_F32, 1, 1, 0); k++;
#undef NM
    }
#undef ADD
    FILE *f = fopen(path, "wb");
    if (!f)
        return 0;
    wr_u32(f, GGUF_MAGIC); wr_u32(f, 3);
    wr_u64(f, (uint64_t)nt); wr_u64(f, 30);
    k4_s(f, "general.architecture", "gemma4");
    k4_s(f, "general.name", "synthetic gemma4");
    k4_s(f, "tokenizer.ggml.model", "gemma4");
    wr_str(f, "tokenizer.ggml.tokens"); wr_u32(f, GGUF_TYPE_ARRAY);
    wr_u32(f, GGUF_TYPE_STRING); wr_u64(f, V);
    for (int i = 0; i < V; i++) {
        char tok[24];
        if (i == 1) snprintf(tok, sizeof(tok), "<eos>");
        else if (i == 2) snprintf(tok, sizeof(tok), "<bos>");
        else if (i == 50) snprintf(tok, sizeof(tok), "<|tool_response>");
        else if (i == 105) snprintf(tok, sizeof(tok), "<|turn>");
        else if (i == 106) snprintf(tok, sizeof(tok), "<turn|>");
        else snprintf(tok, sizeof(tok), "token%d", i);
        wr_str(f, tok);
    }
    wr_str(f, "tokenizer.ggml.scores"); wr_u32(f, GGUF_TYPE_ARRAY);
    wr_u32(f, GGUF_TYPE_FLOAT32); wr_u64(f, V);
    float *scores = calloc((size_t)V, sizeof(*scores));
    if (!scores) { fclose(f); return 0; }
    wr_all(f, scores, 4 * (size_t)V);
    free(scores);
    wr_str(f, "tokenizer.ggml.token_type"); wr_u32(f, GGUF_TYPE_ARRAY);
    wr_u32(f, GGUF_TYPE_INT32); wr_u64(f, V);
    for (int i = 0; i < V; i++) {
        int32_t t = i == 1 || i == 2 || i == 50 || i == 105 || i == 106 ? 3 : 1;
        wr_all(f, &t, 4);
    }
    wr_str(f, "tokenizer.ggml.merges"); wr_u32(f, GGUF_TYPE_ARRAY);
    wr_u32(f, GGUF_TYPE_STRING); wr_u64(f, 0);
    k4_u(f, "tokenizer.ggml.bos_token_id", 2);
    k4_u(f, "tokenizer.ggml.eos_token_id", 106);
    wr_str(f, "tokenizer.ggml.add_bos_token"); wr_u32(f, GGUF_TYPE_BOOL);
    {
        uint8_t one = 1;
        wr_all(f, &one, 1);
    }
    k4_u(f, "gemma4.block_count", L);
    k4_u(f, "gemma4.context_length", 8);
    k4_u(f, "gemma4.embedding_length", E);
    k4_u(f, "gemma4.embedding_length_per_layer_input", P);
    k4_u(f, "gemma4.feed_forward_length", FF);
    k4_u(f, "gemma4.attention.head_count", NH);
    k4_u(f, "gemma4.attention.head_count_kv", NKV);
    k4_u(f, "gemma4.attention.key_length", GHD);
    k4_u(f, "gemma4.attention.key_length_swa", SHD);
    k4_u(f, "gemma4.attention.value_length", GHD);
    k4_u(f, "gemma4.attention.value_length_swa", SHD);
    k4_u(f, "gemma4.attention.shared_kv_layers", 4);
    k4_u(f, "gemma4.attention.sliding_window", 4);
    wr_str(f, "gemma4.attention.sliding_window_pattern");
    wr_u32(f, GGUF_TYPE_ARRAY); wr_u32(f, GGUF_TYPE_BOOL); wr_u64(f, L);
    const uint8_t pattern[L] = { 1, 1, 1, 0, 1, 1, 1, 0 };
    wr_all(f, pattern, L);
    k4_f(f, "gemma4.attention.layer_norm_rms_epsilon", 1e-5f);
    k4_f(f, "gemma4.final_logit_softcapping", 30.0f);
    k4_f(f, "gemma4.rope.freq_base", 1000000.0f);
    k4_f(f, "gemma4.rope.freq_base_swa", 10000.0f);
    k4_u(f, "gemma4.rope.dimension_count", GHD);
    k4_u(f, "gemma4.rope.dimension_count_swa", SHD);
    uint64_t off = 0, offs[4 + L * 17];
    for (int i = 0; i < nt; i++) {
        offs[i] = off;
        uint64_t ne = ts[i].d0 * (ts[i].nd > 1 ? ts[i].d1 : 1);
        uint64_t nb = ne / ggml_block_size(ts[i].type) * ggml_type_size(ts[i].type);
        off += (nb + 31) & ~(uint64_t)31;
    }
    for (int i = 0; i < nt; i++) {
        wr_str(f, ts[i].name); wr_u32(f, (uint32_t)ts[i].nd);
        wr_u64(f, ts[i].d0);
        if (ts[i].nd > 1) wr_u64(f, ts[i].d1);
        wr_u32(f, ts[i].type); wr_u64(f, offs[i]);
    }
    long pos = ftell(f);
    wr_pad0(f, (size_t)((32 - (pos % 32)) % 32));
    for (int i = 0; i < nt; i++) {
        uint64_t ne = ts[i].d0 * (ts[i].nd > 1 ? ts[i].d1 : 1);
        uint32_t bs = ggml_block_size(ts[i].type), tsz = ggml_type_size(ts[i].type);
        uint64_t nb = ne / bs * tsz;
        uint8_t *buf = calloc(1, (size_t)nb);
        if (!buf) { fclose(f); return 0; }
        if (ts[i].type == GGML_TYPE_F32) {
            float *fp = (float *)buf;
            int is_norm = strstr(ts[i].name, "_norm.weight") != NULL;
            int is_freqs = strstr(ts[i].name, "rope_freqs") != NULL;
            int is_scale = strstr(ts[i].name, "layer_output_scale") != NULL;
            for (uint64_t j = 0; j < ne; j++) {
                if (is_freqs)
                    fp[j] = j < GHD / 8 ? 1.0f : 1e30f;
                else if (is_norm)
                    fp[j] = 1.0f + frand() * 0.2f;
                else if (is_scale)
                    fp[j] = 0.9f + frand() * 0.2f;
                else
                    fp[j] = frand() * 0.1f;
            }
        } else if (ts[i].type == GGML_TYPE_BF16) {
            uint16_t *bp = (uint16_t *)buf;
            for (uint64_t j = 0; j < ne; j++) {
                float v = frand() * 0.1f;
                uint32_t u;
                memcpy(&u, &v, 4);
                bp[j] = (uint16_t)(u >> 16);
            }
        } else {
            for (uint64_t b = 0; b < ne / bs; b++) {
                uint8_t *blk = buf + b * tsz;
                if (ts[i].type == GGML_TYPE_Q6_K) {
                    for (int j = 0; j < 192; j++) blk[j] = (uint8_t)(lcg >> 16);
                    for (int j = 0; j < 16; j++)
                        blk[192 + j] = (uint8_t)(int8_t)((lcg >> 16) % 15 - 7);
                    uint16_t d = f2h(0.001f + frand() * 0.004f);
                    memcpy(blk + 208, &d, 2);
                } else {
                    uint16_t d = f2h(0.002f + frand() * 0.006f);
                    uint16_t dm = f2h(0.001f + frand() * 0.003f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                    for (uint32_t j = 4; j < tsz; j++) blk[j] = (uint8_t)(lcg >> 16);
                }
            }
        }
        wr_all(f, buf, (size_t)nb);
        free(buf);
        uint64_t pad = ((nb + 31) & ~(uint64_t)31) - nb;
        wr_pad0(f, (size_t)pad);
    }
    fclose(f);
    return wr_err ? 0 : 1;
}

/* Synthetic Qwen3.5: 8 layers, gated delta net except the full attention
 * layers 3 and 7; 2 key heads / 4 value heads (value heads tile the key
 * heads), 2/1 query/KV heads of 128 dims with 32 rotary dims.  The quantized
 * file mixes Q4_K, Q6_K, Q5_K and Q8_0. An explicit embedding type also
 * exercises tied packed heads and attention query/gate row slices.
 * mtp 1 adds the MTP block (blk.8); mtp 2 also a trimmed draft head of 64
 * rows copied from token_embd, as Tandem's make_draft_head.py builds it. */
static uint8_t rbyte(void)
{
    lcg = lcg * 1664525u + 1013904223u;
    return (uint8_t)(lcg >> 24);
}

static int syn35_write_with_embedding(const char *path, int quantized, int ctx,
                                      int mtp, uint32_t packed_embedding)
{
    enum { L = 8, E = 256, FF = 512, NH = 2, NKV = 1, HD = 128, ROT = 32,
           HK = 2, HV = 4, S = 64, CK = 4, V = 256, ND = 64,
           C = (2 * HK + HV) * S, VD = HV * S, QD = NH * HD, KD = NKV * HD,
           MAXT = 2 + (L + 1) * 14 + 8 };
    tsyn ts[MAXT];
    int nt = 0;
    static char names[L + 1][20][48];
#define ADD(nm, t, ndims, a, b) do { ts[nt].name = nm; ts[nt].type = t; \
    ts[nt].nd = ndims; ts[nt].d0 = a; ts[nt].d1 = b; nt++; } while (0)
    uint32_t q4 = quantized ? GGML_TYPE_Q4_K : GGML_TYPE_F32;
    uint32_t q6 = quantized ? GGML_TYPE_Q6_K : GGML_TYPE_F32;
    uint32_t q5 = quantized ? GGML_TYPE_Q5_K : GGML_TYPE_F32;
    uint32_t q8 = quantized ? GGML_TYPE_Q8_0 : GGML_TYPE_F32;
    uint32_t embedding = packed_embedding ? packed_embedding : q6;
    ADD("token_embd.weight", embedding, 2, E, V);
    ADD("output_norm.weight", GGML_TYPE_F32, 1, E, 0);
    for (int l = 0; l < L + (mtp ? 1 : 0); l++) {
        int k = 0;
#define NM(suf) (snprintf(names[l][k], sizeof(names[l][k]), \
                          "blk.%d.%s", l, suf), names[l][k])
        ADD(NM("attn_norm.weight"), GGML_TYPE_F32, 1, E, 0); k++;
        if (l % 4 != 3 && l < L) {
            ADD(NM("attn_qkv.weight"), q6, 2, E, C); k++;
            ADD(NM("attn_gate.weight"), q4, 2, E, VD); k++;
            ADD(NM("ssm_conv1d.weight"), GGML_TYPE_F32, 2, CK, C); k++;
            ADD(NM("ssm_dt.bias"), GGML_TYPE_F32, 1, HV, 0); k++;
            ADD(NM("ssm_a"), GGML_TYPE_F32, 1, HV, 0); k++;
            ADD(NM("ssm_alpha.weight"), GGML_TYPE_F32, 2, E, HV); k++;
            ADD(NM("ssm_beta.weight"), GGML_TYPE_F32, 2, E, HV); k++;
            ADD(NM("ssm_norm.weight"), GGML_TYPE_F32, 1, S, 0); k++;
            ADD(NM("ssm_out.weight"), q5, 2, VD, E); k++;
        } else {
            ADD(NM("attn_q.weight"), packed_embedding ? embedding : q4, 2, E, 2 * QD); k++;
            ADD(NM("attn_k.weight"), q4, 2, E, KD); k++;
            ADD(NM("attn_v.weight"), q6, 2, E, KD); k++;
            ADD(NM("attn_output.weight"), q4, 2, QD, E); k++;
            ADD(NM("attn_q_norm.weight"), GGML_TYPE_F32, 1, HD, 0); k++;
            ADD(NM("attn_k_norm.weight"), GGML_TYPE_F32, 1, HD, 0); k++;
        }
        ADD(NM("post_attention_norm.weight"), GGML_TYPE_F32, 1, E, 0); k++;
        ADD(NM("ffn_gate.weight"), l == 1 ? q8 : q4, 2, E, FF); k++;
        ADD(NM("ffn_up.weight"), q4, 2, E, FF); k++;
        ADD(NM("ffn_down.weight"), q6, 2, FF, E); k++;
        if (l == L) {   /* the MTP block */
            ADD(NM("nextn.eh_proj.weight"), q8, 2, 2 * E, E); k++;
            ADD(NM("nextn.enorm.weight"), GGML_TYPE_F32, 1, E, 0); k++;
            ADD(NM("nextn.hnorm.weight"), GGML_TYPE_F32, 1, E, 0); k++;
            ADD(NM("nextn.shared_head_norm.weight"), GGML_TYPE_F32, 1, E, 0); k++;
            if (mtp == 2) {
                ADD(NM("nextn.draft_head.weight"), embedding, 2, E, ND); k++;
                ADD(NM("nextn.draft_ids.weight"), GGML_TYPE_I32, 1, ND, 0); k++;
            }
        }
#undef NM
    }
#undef ADD
    FILE *f = fopen(path, "wb");
    if (!f)
        return 0;
    wr_u32(f, GGUF_MAGIC); wr_u32(f, 3);
    wr_u64(f, (uint64_t)nt); wr_u64(f, 21);
    k4_s(f, "general.architecture", "qwen35");
    k4_s(f, "general.name", "synthetic qwen35");
    k4_u(f, "qwen35.block_count", L + (mtp ? 1 : 0));
    k4_u(f, "qwen35.nextn_predict_layers", mtp ? 1 : 0);
    k4_u(f, "qwen35.context_length", (uint32_t)ctx);
    k4_u(f, "qwen35.embedding_length", E);
    k4_u(f, "qwen35.feed_forward_length", FF);
    k4_u(f, "qwen35.attention.head_count", NH);
    k4_u(f, "qwen35.attention.head_count_kv", NKV);
    k4_u(f, "qwen35.attention.key_length", HD);
    k4_u(f, "qwen35.attention.value_length", HD);
    k4_f(f, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    k4_f(f, "qwen35.rope.freq_base", 10000000.0f);
    k4_u(f, "qwen35.rope.dimension_count", ROT);
    wr_str(f, "qwen35.rope.dimension_sections"); wr_u32(f, GGUF_TYPE_ARRAY);
    wr_u32(f, GGUF_TYPE_INT32); wr_u64(f, 4);
    const int32_t sections[4] = { 11, 11, 10, 0 };
    wr_all(f, sections, 16);
    k4_u(f, "qwen35.ssm.conv_kernel", CK);
    k4_u(f, "qwen35.ssm.state_size", S);
    k4_u(f, "qwen35.ssm.group_count", HK);
    k4_u(f, "qwen35.ssm.time_step_rank", HV);
    k4_u(f, "qwen35.ssm.inner_size", VD);
    k4_u(f, "qwen35.full_attention_interval", 4);
    uint64_t off = 0, offs[MAXT];
    for (int i = 0; i < nt; i++) {
        offs[i] = off;
        uint64_t ne = ts[i].d0 * (ts[i].nd > 1 ? ts[i].d1 : 1);
        uint64_t nb = ne / ggml_block_size(ts[i].type) * ggml_type_size(ts[i].type);
        off += (nb + 31) & ~(uint64_t)31;
    }
    for (int i = 0; i < nt; i++) {
        wr_str(f, ts[i].name); wr_u32(f, (uint32_t)ts[i].nd);
        wr_u64(f, ts[i].d0);
        if (ts[i].nd > 1) wr_u64(f, ts[i].d1);
        wr_u32(f, ts[i].type); wr_u64(f, offs[i]);
    }
    long pos = ftell(f);
    wr_pad0(f, (size_t)((32 - (pos % 32)) % 32));
    uint8_t *emb = NULL;   /* token_embd bytes, for the draft head rows */
    size_t emb_row = (size_t)E / ggml_block_size(embedding) * ggml_type_size(embedding);
    for (int i = 0; i < nt; i++) {
        uint64_t ne = ts[i].d0 * (ts[i].nd > 1 ? ts[i].d1 : 1);
        uint32_t bs = ggml_block_size(ts[i].type), tsz = ggml_type_size(ts[i].type);
        uint64_t nb = ne / bs * tsz;
        uint8_t *buf = calloc(1, (size_t)nb);
        if (!buf) { fclose(f); free(emb); return 0; }
        const char *nm = ts[i].name;
        size_t nl = strlen(nm);
        int is_a = nl > 6 && strcmp(nm + nl - 6, ".ssm_a") == 0;
        if (strstr(nm, "nextn.draft_ids")) {
            int32_t *ids = (int32_t *)buf;
            for (int j = 0; j < ND; j++)
                ids[j] = (j * 5 + 3) % V;
        } else if (strstr(nm, "nextn.draft_head")) {
            for (int j = 0; j < ND; j++)
                memcpy(buf + (size_t)j * emb_row,
                       emb + (size_t)((j * 5 + 3) % V) * emb_row, emb_row);
        } else if (ts[i].type == GGML_TYPE_F32) {
            float *fp = (float *)buf;
            for (uint64_t j = 0; j < ne; j++) {
                if (strstr(nm, "norm.weight"))
                    fp[j] = 1.0f + frand() * 0.2f;
                else if (is_a)
                    fp[j] = -(0.5f + frand() + 0.5f);   /* -exp(A_log) < 0 */
                else if (strstr(nm, "ssm_dt"))
                    fp[j] = frand() * 0.5f;
                else if (strstr(nm, "ssm_conv1d"))
                    fp[j] = frand() * 0.6f;
                else
                    fp[j] = frand() * 0.1f;
            }
        } else {
            for (uint64_t b = 0; b < ne / bs; b++) {
                uint8_t *blk = buf + b * tsz;
                for (uint32_t j = 0; j < tsz; j++)
                    blk[j] = rbyte();
                if (ts[i].type == GGML_TYPE_Q6_K) {
                    for (int j = 0; j < 16; j++)
                        blk[192 + j] = (uint8_t)(int8_t)(rbyte() % 15 - 7);
                    uint16_t d = f2h(0.001f + (frand() + 0.5f) * 0.004f);
                    memcpy(blk + 208, &d, 2);
                } else if (ts[i].type == GGML_TYPE_Q8_0) {
                    uint16_t d = f2h(0.0005f + (frand() + 0.5f) * 0.001f);
                    memcpy(blk, &d, 2);
                } else {   /* Q4_K / Q5_K: d, dmin, then scales and quants */
                    uint16_t d = f2h(0.002f + (frand() + 0.5f) * 0.006f);
                    uint16_t dm = f2h(0.001f + (frand() + 0.5f) * 0.003f);
                    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
                }
            }
        }
        if (i == 0) {
            emb = malloc((size_t)nb);
            if (!emb) { fclose(f); free(buf); return 0; }
            memcpy(emb, buf, (size_t)nb);
        }
        wr_all(f, buf, (size_t)nb);
        free(buf);
        uint64_t pad = ((nb + 31) & ~(uint64_t)31) - nb;
        wr_pad0(f, (size_t)pad);
    }
    free(emb);
    fclose(f);
    return wr_err ? 0 : 1;
}

static int syn35_write(const char *path, int quantized, int ctx, int mtp)
{
    return syn35_write_with_embedding(path, quantized, ctx, mtp, 0);
}

/* ---------------- fixture completeness check ---------------- */

/* The 8gen3 board drops whole writes under block-cache pressure: phase R
 * caught a 786,432-byte tensor write returning 0 with errno 0, and a selftest
 * run left a gemma4 fixture 524,288 bytes short.  EwokOS stdio neither reports
 * the short count nor sets ferror(), so a writer cannot see it - but a dropped
 * payload write leaves the header parsing perfectly while the file is short.
 * Recompute the size the tensor table implies and compare it with what is
 * actually on disk. */
#define SYN_HDR_MAX (512 * 1024)

static const uint8_t *sv_p;
static size_t sv_left;

static int sv_need(size_t n) { return sv_left >= n; }

static uint32_t sv_u32(void)
{
    uint32_t v;
    memcpy(&v, sv_p, 4);
    sv_p += 4;
    sv_left -= 4;
    return v;
}

static uint64_t sv_u64(void)
{
    uint64_t v;
    memcpy(&v, sv_p, 8);
    sv_p += 8;
    sv_left -= 8;
    return v;
}

/* step over one KV value; 0 if it runs off the buffer */
static int sv_skip(uint32_t t)
{
    size_t w;
    switch (t) {
    case GGUF_TYPE_UINT8:
    case GGUF_TYPE_INT8:
    case GGUF_TYPE_BOOL:
        w = 1;
        break;
    case GGUF_TYPE_UINT16:
    case GGUF_TYPE_INT16:
        w = 2;
        break;
    case GGUF_TYPE_UINT32:
    case GGUF_TYPE_INT32:
    case GGUF_TYPE_FLOAT32:
        w = 4;
        break;
    case GGUF_TYPE_UINT64:
    case GGUF_TYPE_INT64:
    case GGUF_TYPE_FLOAT64:
        w = 8;
        break;
    case GGUF_TYPE_STRING:
        if (!sv_need(8))
            return 0;
        w = (size_t)sv_u64();
        break;
    case GGUF_TYPE_ARRAY: {
        if (!sv_need(12))
            return 0;
        uint32_t et = sv_u32();
        uint64_t cnt = sv_u64();
        for (uint64_t i = 0; i < cnt; i++)
            if (!sv_skip(et))
                return 0;
        return 1;
    }
    default:
        return 0;
    }
    if (!sv_need(w))
        return 0;
    sv_p += w;
    sv_left -= w;
    return 1;
}

static int syn_verify(const char *path)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return 0;
    int ok = 0;
    uint8_t *hb = (uint8_t *)malloc(SYN_HDR_MAX);
    if (!hb) {
        close(fd);
        return 0;
    }

    off_t size = lseek(fd, 0, SEEK_END);
    if (size < 24 || lseek(fd, 0, SEEK_SET) != 0)
        goto out;

    size_t hlen = 0;
    while (hlen < SYN_HDR_MAX) {
        ssize_t r = read(fd, hb + hlen, SYN_HDR_MAX - hlen);
        if (r <= 0)
            break;
        hlen += (size_t)r;
    }

    sv_p = hb;
    sv_left = hlen;
    if (!sv_need(24))
        goto out;
    if (sv_u32() != GGUF_MAGIC || sv_u32() != 3)
        goto out;
    uint64_t nt = sv_u64();
    uint64_t nkv = sv_u64();

    for (uint64_t i = 0; i < nkv; i++) {
        if (!sv_need(8))
            goto out;
        size_t kl = (size_t)sv_u64();
        if (!sv_need(kl + 4))
            goto out;
        sv_p += kl;
        sv_left -= kl;
        if (!sv_skip(sv_u32()))
            goto out;
    }

    uint64_t off = 0;
    for (uint64_t i = 0; i < nt; i++) {
        if (!sv_need(8))
            goto out;
        size_t nl = (size_t)sv_u64();
        if (!sv_need(nl + 4))
            goto out;
        sv_p += nl;
        sv_left -= nl;
        uint32_t nd = sv_u32();
        if (nd > 4 || !sv_need((size_t)nd * 8 + 12))
            goto out;
        uint64_t ne = 1;
        for (uint32_t d = 0; d < nd; d++)
            ne *= sv_u64();
        uint32_t type = sv_u32();
        uint64_t toff = sv_u64();
        uint32_t bs = ggml_block_size(type), tsz = ggml_type_size(type);
        if (!bs || !tsz || toff != off)
            goto out;      /* the tensor table disagrees with itself */
        off += (ne / bs * tsz + 31) & ~(uint64_t)31;
    }

    {
        size_t hdr_end = hlen - sv_left;
        uint64_t expect = (uint64_t)((hdr_end + 31) & ~(size_t)31) + off;
        if (expect != (uint64_t)size) {
            printf("  %s: table implies %llu bytes, %lld on disk\n", path,
                   (unsigned long long)expect, (long long)size);
            goto out;
        }
    }
    ok = 1;
out:
    free(hb);
    close(fd);
    return ok;
}

/* Run a fixture writer and prove the file it left behind is complete; retry
 * from a clean slate when it is not.  Every writer draws its weights from
 * lcg, so each attempt restores it to hand back the fixture the reference
 * path expects. */
#define SYN_WRITE(path, call)                                            \
    do {                                                                 \
        const uint32_t lcg0_ = lcg;                                      \
        int ok_ = 0;                                                     \
        for (int at_ = 0; at_ < 3 && !ok_; at_++) {                      \
            if (at_)                                                     \
                remove(path);                                            \
            lcg = lcg0_;                                                 \
            wr_err = 0;                                                  \
            wr_cap = NULL;                                               \
            ok_ = (call) && syn_verify(path);                            \
            if (!ok_)                                                    \
                printf("syn write: %s incomplete (attempt %d)\n",        \
                       path, at_ + 1);                                   \
        }                                                                \
        if (!ok_) {                                                      \
            printf("cannot write %s\n", path);                           \
            return 1;                                                    \
        }                                                                \
    } while (0)

/* Synthetic qwen4exp (q4o Qwen4 MoE): 4 layers, layer 3 QSA full attention
 * and layers 0..2 gated delta net; hc=2 wide residual streams, low rank 64;
 * routed experts (read per token by the MoE correctness path), shared
 * expert, F32 router; PLE on layers 1/2 with the table in an EXTERNAL
 * "ngram-" shard (syn4e_shard_path), like the real model's second shard.
 * iq 0: F32 experts, 256 of tiny FF=32.  Otherwise et is the routed-expert
 * i-quant type (IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M/IQ4_XS/
 * IQ4_NL; the dequant -> F32 GEMV path and the stage-9 quantized iq*_gemv
 * path as A/B), FF=256 so every row is a whole block, 32 experts to keep
 * the file small; the PLE table shard is Q8_0 like the real
 * ngram-Qwen4-...-Q8_0.gguf.  No feed_forward_length metadata: n_ff
 * must come from the ffn_gate_exps dims.  ctx / topk: context length and
 * indexer top_k; the long-context check shrinks topk so the lightning
 * indexer's block selection leaves its identity regime early. */
static void k4_au(FILE *f, const char *key, const uint32_t *v, int n)
{
    wr_str(f, key); wr_u32(f, GGUF_TYPE_ARRAY);
    wr_u32(f, GGUF_TYPE_UINT32); wr_u64(f, (uint64_t)n);
    wr_all(f, v, 4 * (size_t)n);
}

/* the external PLE table shard path: "ngram-" + the main GGUF's basename,
 * same directory (the engine's external-shard derivation) */
static void syn4e_shard_path(const char *path, char *out, size_t cap)
{
    const char *slash = strrchr(path, '/');
    if (slash)
        snprintf(out, cap, "%.*s/ngram-%s", (int)(slash - path), path,
                 slash + 1);
    else
        snprintf(out, cap, "ngram-%s", path);
}

/* LLM_KEEP_SYN=1 leaves the synthetic fixtures on disk so --gen-ids and
 * other modes can be driven against the same model the selftest used. */
static void syn_remove(const char *path)
{
    if (!getenv("LLM_KEEP_SYN"))
        remove(path);
}

/* the header image is captured while it is written and compared against the
 * file read back afterwards; 8 KiB is the real size, the bound is generous */
#define SYN4E_HDR_MAX (64 * 1024)

static int syn4e_write_once(const char *path, uint32_t et, int ctx, int topk,
                            uint8_t *hdr, size_t *hdrlen, uint64_t *dstart,
                            uint64_t *total, uint64_t *stotal)
{
    enum { L = 4, E = 256, HC = 2, LO = 64, HCD = HC * E,
           NH = 2, NKV = 1, HD = 128, ROT = 32,
           HK = 2, HV = 4, S = 64, CK = 4,
           C = (2 * HK + HV) * S, VD = HV * S,
           QD = NH * HD, KD = NKV * HD,
           NU = 8, V = 256,
           IDXD = 32, IDXH = 2,
           PD = 64, NG = 3, HPN = 2, NHDS = (NG - 1) * HPN, PCK = 3,
           PV = 64, PTROWS = NHDS * PV,
           MAXT = 6 + L * 28 };
    const int iq = et != GGML_TYPE_F32;
    const int FF = iq ? 256 : 32;
    const int NE = iq ? 32 : 256;
    tsyn ts[MAXT];
    int nt = 0;
    static char names[L][28][48];
#define ADD(nm, t, ndims, a, b) do { ts[nt].name = nm; ts[nt].type = t; \
    ts[nt].nd = ndims; ts[nt].d0 = a; ts[nt].d1 = b; ts[nt].d2 = 0; \
    nt++; } while (0)
#define ADD3(nm, t, a, b, c) do { ts[nt].name = nm; ts[nt].type = t; \
    ts[nt].nd = 3; ts[nt].d0 = a; ts[nt].d1 = b; ts[nt].d2 = c; \
    nt++; } while (0)
    ADD("token_embd.weight", GGML_TYPE_F32, 2, E, V);
    ADD("output.weight", GGML_TYPE_F32, 2, E, V);
    ADD("output_hc_norm.weight", GGML_TYPE_F32, 1, HCD, 0);
    ADD("output_hc_down.weight", GGML_TYPE_F32, 2, HCD, LO);
    ADD("output_hc_up.weight", GGML_TYPE_F32, 2, LO, HCD);
    /* per_layer_token_embd.weight lives in the external ngram shard,
     * written after the main file below */
    for (int l = 0; l < L; l++) {
        int k = 0;
#define NM(suf) (snprintf(names[l][k], sizeof(names[l][k]), \
                          "blk.%d.%s", l, suf), names[l][k])
        ADD(NM("hc_attn_norm.weight"), GGML_TYPE_F32, 1, HCD, 0); k++;
        ADD(NM("hc_attn_down_inject.weight"), GGML_TYPE_F32, 2, HCD, LO + HC); k++;
        ADD(NM("hc_attn_up.weight"), GGML_TYPE_F32, 2, LO, HCD); k++;
        ADD(NM("hc_ffn_norm.weight"), GGML_TYPE_F32, 1, HCD, 0); k++;
        ADD(NM("hc_ffn_down_inject.weight"), GGML_TYPE_F32, 2, HCD, LO + HC); k++;
        ADD(NM("hc_ffn_up.weight"), GGML_TYPE_F32, 2, LO, HCD); k++;
        if (l == 3) {   /* QSA full attention */
            ADD(NM("attn_q.weight"), GGML_TYPE_F32, 2, E, 2 * QD); k++;
            ADD(NM("attn_k.weight"), GGML_TYPE_F32, 2, E, KD); k++;
            ADD(NM("attn_v.weight"), GGML_TYPE_F32, 2, E, KD); k++;
            ADD(NM("attn_output.weight"), GGML_TYPE_F32, 2, QD, E); k++;
            ADD(NM("attn_q_norm.weight"), GGML_TYPE_F32, 1, HD, 0); k++;
            ADD(NM("attn_k_norm.weight"), GGML_TYPE_F32, 1, HD, 0); k++;
            ADD(NM("indexer.q_proj.weight"), GGML_TYPE_F32, 2, E, IDXD * IDXH); k++;
            ADD(NM("indexer.k_proj.weight"), GGML_TYPE_F32, 2, E, IDXD); k++;
            ADD(NM("indexer.q_norm.weight"), GGML_TYPE_F32, 1, IDXD, 0); k++;
            ADD(NM("indexer.k_norm.weight"), GGML_TYPE_F32, 1, IDXD, 0); k++;
        } else {        /* gated delta net */
            ADD(NM("attn_qkv_gate.weight"), GGML_TYPE_F32, 2, E, C + VD); k++;
            ADD(NM("ssm_beta_alpha.weight"), GGML_TYPE_F32, 2, E, 2 * HV); k++;
            ADD(NM("ssm_conv1d.weight"), GGML_TYPE_F32, 2, CK, C); k++;
            ADD(NM("ssm_dt.bias"), GGML_TYPE_F32, 1, HV, 0); k++;
            ADD(NM("ssm_a"), GGML_TYPE_F32, 1, HV, 0); k++;
            ADD(NM("ssm_norm.weight"), GGML_TYPE_F32, 1, S, 0); k++;
            ADD(NM("ssm_out.weight"), GGML_TYPE_F32, 2, VD, E); k++;
        }
        ADD(NM("ffn_gate_inp.weight"), GGML_TYPE_F32, 2, E, NE); k++;
        ADD3(NM("ffn_gate_exps.weight"), et, E, FF, NE); k++;
        ADD3(NM("ffn_up_exps.weight"), et, E, FF, NE); k++;
        ADD3(NM("ffn_down_exps.weight"), et, FF, E, NE); k++;
        ADD(NM("ffn_gate_shexp.weight"), GGML_TYPE_F32, 2, E, FF); k++;
        ADD(NM("ffn_up_shexp.weight"), GGML_TYPE_F32, 2, E, FF); k++;
        ADD(NM("ffn_down_shexp.weight"), GGML_TYPE_F32, 2, FF, E); k++;
        ADD(NM("ffn_gate_inp_shexp.weight"), GGML_TYPE_F32, 2, E, 1); k++;
        if (l == 1 || l == 2) {   /* PLE layers */
            ADD(NM("ple_key.weight"), GGML_TYPE_F32, 2, E, HCD); k++;
            ADD(NM("ple_value.weight"), GGML_TYPE_F32, 2, E, E); k++;
            ADD(NM("ple_norm_key.weight"), GGML_TYPE_F32, 1, HCD, 0); k++;
            ADD(NM("ple_norm_query.weight"), GGML_TYPE_F32, 1, HCD, 0); k++;
            ADD(NM("ple_norm_conv.weight"), GGML_TYPE_F32, 1, HCD, 0); k++;
            ADD(NM("ple_conv1d.weight"), GGML_TYPE_F32, 2, PCK, HCD); k++;
        }
#undef NM
    }
#undef ADD3
#undef ADD
    FILE *f = fopen(path, "wb");
    if (!f)
        return 0;
    wr_cap = hdr; wr_cap_cap = SYN4E_HDR_MAX; wr_cap_len = 0;
    wr_u32(f, GGUF_MAGIC); wr_u32(f, 3);
    wr_u64(f, (uint64_t)nt); wr_u64(f, 33);
    k4_s(f, "general.architecture", "qwen4exp");
    k4_s(f, "general.name", "synthetic qwen4exp");
    k4_u(f, "qwen4exp.block_count", L);
    k4_u(f, "qwen4exp.context_length", (uint32_t)ctx);
    k4_u(f, "qwen4exp.embedding_length", E);
    k4_u(f, "qwen4exp.attention.head_count", NH);
    k4_u(f, "qwen4exp.attention.head_count_kv", NKV);
    k4_u(f, "qwen4exp.attention.key_length", HD);
    k4_u(f, "qwen4exp.rope.dimension_count", ROT);
    k4_f(f, "qwen4exp.rope.freq_base", 10000.0f);
    k4_f(f, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    k4_u(f, "qwen4exp.attention.indexer.key_length", IDXD);
    k4_u(f, "qwen4exp.attention.indexer.head_count", IDXH);
    k4_u(f, "qwen4exp.attention.indexer.top_k", (uint32_t)topk);
    const uint32_t cr[L] = { 0, 0, 0, 4 };
    k4_au(f, "qwen4exp.attention.compress_ratios", cr, L);
    k4_u(f, "qwen4exp.hyper_connection.count", HC);
    k4_u(f, "qwen4exp.hyper_connection.low_rank", LO);
    k4_u(f, "qwen4exp.ssm.conv_kernel", CK);
    k4_u(f, "qwen4exp.ssm.state_size", S);
    k4_u(f, "qwen4exp.ssm.group_count", HK);
    k4_u(f, "qwen4exp.ssm.time_step_rank", HV);
    k4_u(f, "qwen4exp.ssm.inner_size", VD);
    k4_u(f, "qwen4exp.expert_count", NE);
    k4_u(f, "qwen4exp.expert_used_count", NU);
    k4_u(f, "qwen4exp.embedding_length_per_layer_input", PD);
    k4_u(f, "qwen4exp.ple.ngram_size", NG);
    k4_u(f, "qwen4exp.ple.heads_per_ngram", HPN);
    k4_u(f, "qwen4exp.ple.conv_kernel", PCK);
    k4_u(f, "qwen4exp.ple.eos_token_id", 1);
    const uint32_t mult[NG] = { 1000003, 1000033, 1000037 };
    k4_au(f, "qwen4exp.ple.layer_multipliers", mult, NG);
    const uint32_t hoff[NHDS] = { 0, PV, 2 * PV, 3 * PV };
    k4_au(f, "qwen4exp.ple.head_offsets", hoff, NHDS);
    const uint32_t hvoc[NHDS] = { PV, PV, PV, PV };
    k4_au(f, "qwen4exp.ple.head_vocab_sizes", hvoc, NHDS);
    const uint32_t pl[2] = { 1, 2 };
    k4_au(f, "qwen4exp.ple.layers", pl, 2);
    uint64_t off = 0, offs[MAXT];
    for (int i = 0; i < nt; i++) {
        offs[i] = off;
        uint64_t ne = ts[i].d0 * (ts[i].nd > 1 ? ts[i].d1 : 1) *
                      (ts[i].nd > 2 ? ts[i].d2 : 1);
        uint64_t nb = ne / ggml_block_size(ts[i].type) * ggml_type_size(ts[i].type);
        off += (nb + 31) & ~(uint64_t)31;
    }
    for (int i = 0; i < nt; i++) {
        wr_str(f, ts[i].name); wr_u32(f, (uint32_t)ts[i].nd);
        wr_u64(f, ts[i].d0);
        if (ts[i].nd > 1) wr_u64(f, ts[i].d1);
        if (ts[i].nd > 2) wr_u64(f, ts[i].d2);
        wr_u32(f, ts[i].type); wr_u64(f, offs[i]);
    }
    /* the header image ends with the tensor-info table */
    *hdrlen = wr_cap_len;
    wr_cap = NULL;
    long pos = ftell(f);
    /* every header byte went through wr_all(), so the file position and the
     * captured length must agree; if they do not something bypassed it */
    if (pos < 0 || (uint64_t)pos != (uint64_t)wr_cap_len)
        wr_err = 1;
    size_t hpad = (size_t)((32 - (pos % 32)) % 32);
    wr_pad0(f, hpad);
    *dstart = (uint64_t)pos + hpad;
    *total = *dstart + off;
    if (wr_err) {
        fclose(f);
        return 0;
    }
    for (int i = 0; i < nt; i++) {
        uint64_t ne = ts[i].d0 * (ts[i].nd > 1 ? ts[i].d1 : 1) *
                      (ts[i].nd > 2 ? ts[i].d2 : 1);
        uint32_t bs = ggml_block_size(ts[i].type);
        uint32_t tsz = ggml_type_size(ts[i].type);
        uint64_t nb = ne / bs * tsz;
        uint8_t *buf = calloc(1, (size_t)nb);
        if (!buf) { fclose(f); return 0; }
        const char *nm = ts[i].name;
        size_t nl = strlen(nm);
        int is_a = nl > 6 && strcmp(nm + nl - 6, ".ssm_a") == 0;
        int is_norm = strstr(nm, "_norm.weight") != NULL ||
                      strstr(nm, "ple_norm_") != NULL;
        if (iq && ts[i].type == et) {
            /* valid pseudo-random i-quant blocks: for every type any bit
             * pattern is a legal grid index / sign mask / sub-scale, only
             * d needs a sane f16.  IQ1_M has no d field: its f16 scale is
             * reassembled from the top nibbles of the four scale words
             * (bytes 49/51/53/55), so those are pinned to a sane f16
             * instead.  The double ref dequantizes the same bytes, so both
             * paths see identical weights. */
            for (uint64_t b = 0; b < ne / bs; b++) {
                uint8_t *blk = buf + b * tsz;
                for (uint32_t j = 0; j < tsz; j++)
                    blk[j] = rbyte();
                uint16_t d = f2h(0.004f + (frand() + 0.5f) * 0.004f);
                if (et == GGML_TYPE_IQ1_M) {
                    blk[49] = (uint8_t)((blk[49] & 0x0F) | ((d & 0xF) << 4));
                    blk[51] = (uint8_t)((blk[51] & 0x0F) | (((d >> 4) & 0xF) << 4));
                    blk[53] = (uint8_t)((blk[53] & 0x0F) | (((d >> 8) & 0xF) << 4));
                    blk[55] = (uint8_t)((blk[55] & 0x0F) | (((d >> 12) & 0xF) << 4));
                } else {
                    memcpy(blk, &d, 2);
                }
            }
        } else {
            float *fp = (float *)buf;
            for (uint64_t j = 0; j < ne; j++) {
                if (is_norm)
                    fp[j] = 1.0f + frand() * 0.2f;
                else if (is_a)
                    fp[j] = -(0.5f + frand() + 0.5f);   /* -exp(A_log) < 0 */
                else if (strstr(nm, "ssm_dt"))
                    fp[j] = frand() * 0.5f;
                else if (strstr(nm, "conv1d"))
                    fp[j] = frand() * 0.6f;
                else if (strstr(nm, "ffn_gate_inp.weight"))
                    fp[j] = frand() * 0.5f;   /* spread the router logits */
                else
                    fp[j] = frand() * 0.1f;
            }
        }
        wr_all(f, buf, (size_t)nb);
        free(buf);
        uint64_t pad = ((nb + 31) & ~(uint64_t)31) - nb;
        wr_pad0(f, (size_t)pad);
    }
    if (wr_err) {
        fclose(f);
        return 0;
    }
    fclose(f);
    /* the external PLE table shard: one tensor, F32 rows (iq 0) or Q8_0
     * blocks (iq 1, the real second shard's type).  Q8_0: pseudo-random qs
     * bytes with a sane f16 d, like syn35_write's Q8_0 tensors. */
    char spath[256];
    syn4e_shard_path(path, spath, sizeof(spath));
    FILE *sf = fopen(spath, "wb");
    if (!sf)
        return 0;
    uint32_t pt = iq ? GGML_TYPE_Q8_0 : GGML_TYPE_F32;
    wr_u32(sf, GGUF_MAGIC); wr_u32(sf, 3);
    wr_u64(sf, 1); wr_u64(sf, 2);
    k4_s(sf, "general.architecture", "qwen4exp");
    k4_s(sf, "general.name", "synthetic qwen4exp ngram shard");
    uint64_t pne = (uint64_t)PD * PTROWS;
    uint32_t pbs = ggml_block_size(pt), ptsz = ggml_type_size(pt);
    uint64_t pnb = pne / pbs * ptsz;
    wr_str(sf, "per_layer_token_embd.weight"); wr_u32(sf, 2);
    wr_u64(sf, PD); wr_u64(sf, PTROWS);
    wr_u32(sf, pt); wr_u64(sf, 0);
    long spos = ftell(sf);
    size_t spad = (size_t)((32 - (spos % 32)) % 32);
    wr_pad0(sf, spad);
    *stotal = (uint64_t)spos + spad + pnb;
    uint8_t *pbuf = calloc(1, (size_t)pnb);
    if (!pbuf) { fclose(sf); return 0; }
    if (pt == GGML_TYPE_F32) {
        float *fp = (float *)pbuf;
        for (uint64_t j = 0; j < pne; j++)
            fp[j] = frand() * 0.5f;
    } else {
        for (uint64_t b = 0; b < pne / pbs; b++) {
            uint8_t *blk = pbuf + b * ptsz;
            for (uint32_t j = 0; j < ptsz; j++)
                blk[j] = rbyte();
            uint16_t d = f2h(0.002f + (frand() + 0.5f) * 0.004f);
            memcpy(blk, &d, 2);
        }
    }
    wr_all(sf, pbuf, (size_t)pnb);
    free(pbuf);
    fclose(sf);
    return wr_err ? 0 : 1;
}

/* Read the file back and prove the header is the one that was written.  The
 * 8gen3 board produced a q4e i-quant fixture whose length was exactly right
 * while its first 17,632 bytes were the external shard's image followed by
 * zeros: EwokOS drops short writes and ferror() is always 0, so the writer
 * could not see it.  Reading back through the VFS does see it. */
static int syn4e_read_at(int fd, uint64_t at, uint8_t *buf, size_t n)
{
    if (lseek(fd, (off_t)at, SEEK_SET) != (off_t)at)
        return 0;
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, buf + got, n - got);
        if (r <= 0)
            return 0;
        got += (size_t)r;
    }
    return 1;
}

static int syn4e_check(const char *path, const uint8_t *hdr, size_t hdrlen,
                       uint64_t dstart, uint64_t total)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return 0;
    int ok = 0;
    size_t cap = hdrlen > 4096 ? hdrlen : 4096;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) {
        close(fd);
        return 0;
    }

    if (lseek(fd, 0, SEEK_END) != (off_t)total)
        goto out;
    if (!syn4e_read_at(fd, 0, buf, hdrlen) || memcmp(buf, hdr, hdrlen) != 0)
        goto out;

    /* three payload windows: the first bytes, the middle and the tail.  The
     * weights are pseudo-random, so an all-zero window is a hole, not data. */
    {
        uint64_t win[3];
        win[0] = dstart;
        win[1] = dstart + (total - dstart) / 2;
        win[2] = total - 4096;
        for (int i = 0; i < 3; i++) {
            uint8_t acc = 0;
            if (!syn4e_read_at(fd, win[i], buf, 4096))
                goto out;
            for (size_t j = 0; j < 4096; j++)
                acc |= buf[j];
            if (!acc)
                goto out;
        }
    }
    ok = 1;
out:
    free(buf);
    close(fd);
    return ok;
}

/* the shard must still be its own one-tensor GGUF */
static int syn4e_check_shard(const char *spath, uint64_t stotal)
{
    int fd = open(spath, O_RDONLY);
    if (fd < 0)
        return 0;
    int ok = 0;
    uint8_t b[24];
    if (lseek(fd, 0, SEEK_END) != (off_t)stotal)
        goto out;
    if (!syn4e_read_at(fd, 0, b, sizeof b))
        goto out;
    {
        uint32_t magic, ver;
        uint64_t nt, nkv;
        memcpy(&magic, b, 4);
        memcpy(&ver, b + 4, 4);
        memcpy(&nt, b + 8, 8);
        memcpy(&nkv, b + 16, 8);
        ok = magic == GGUF_MAGIC && ver == 3 && nt == 1 && nkv == 2;
    }
out:
    close(fd);
    return ok;
}

/* write the fixture, prove it reads back, and retry.  Phase R on the 8gen3
 * board caught the fault this guards against: after a 110 MB fixture had been
 * written, read back and unlinked, the next fixture's first 786,432-byte
 * tensor write returned 0 bytes with errno 0, and the old writer - which
 * never looked at fwrite()'s return - carried on and produced a fixture
 * 786,432 bytes short that still claimed a valid GGUF header.  Both the
 * header and the weights come out of lcg, so every attempt has to restore it
 * to hand back the same fixture the reference path expects.  A retry drops
 * the partial file first so it re-creates from a clean inode and gives the
 * blocks the failed attempt was holding back to the allocator. */
static int syn4e_write(const char *path, uint32_t et, int ctx, int topk)
{
    uint8_t *hdr = (uint8_t *)malloc(SYN4E_HDR_MAX);
    if (!hdr)
        return 0;
    char spath[256];
    syn4e_shard_path(path, spath, sizeof(spath));

    const uint32_t lcg0 = lcg;
    int ok = 0;
    for (int attempt = 0; attempt < 3 && !ok; attempt++) {
        size_t hdrlen = 0;
        uint64_t dstart = 0, total = 0, stotal = 0;
        if (attempt) {
            remove(path);
            remove(spath);
        }
        lcg = lcg0;
        wr_err = 0;
        wr_cap = NULL;
        ok = syn4e_write_once(path, et, ctx, topk, hdr, &hdrlen, &dstart,
                              &total, &stotal) &&
             syn4e_check(path, hdr, hdrlen, dstart, total) &&
             syn4e_check_shard(spath, stotal);
        if (!ok)
            printf("syn4e_write: %s did not read back (attempt %d)\n",
                   path, attempt + 1);
    }
    free(hdr);
    return ok;
}

/* ---------------- check driver ---------------- */

static int argmaxf(const float *x, int n)
{
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    return best;
}

static double max_diff(const float *a, const double *b, int n)
{
    double m = 0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)a[i] - b[i]);
        if (d > m)
            m = d;
    }
    return m;
}

/* steps positions 0..p-1 again, leaving a stateful model's recurrent state
 * where a step at p expects it */
static void replay_prefix(llm_engine *e, const int *tokens, int p)
{
    for (int i = 0; i < p; i++)
        llm_step(e, tokens[i], i, NULL);
}

static int run_checks(llm_engine *e, const char *label)
{
    const llm_cfg *c = llm_config(e);
    printf("== %s: %s embd=%d L=%d heads=%d/%d hd=%d ff=%d vocab=%d ctx=%d ==\n",
           label, llm_arch(e), c->n_embd, c->n_layers, c->n_head, c->n_head_kv,
           c->head_dim, c->n_ff, c->n_vocab, llm_ctx(e));
    int T = T_SEQ;
    int tokens[T_SEQ];
    tokens[0] = 1; tokens[1] = 5; tokens[2] = 9;
    float *li = malloc((size_t)T * c->n_vocab * 4);
    double *lr = malloc((size_t)c->n_vocab * 8);
    float *lb = malloc((size_t)c->n_vocab * 4);
    for (int p = 0; p < T; p++) {
        if (p >= T_PROMPT)
            tokens[p] = argmaxf(li + (size_t)(p - 1) * c->n_vocab, c->n_vocab);
        llm_step(e, tokens[p], p, li + (size_t)p * c->n_vocab);
        llm_ref_forward(e, tokens, p + 1, lr);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "logits pos %d vs double ref", p);
        report(lbl, max_diff(li + (size_t)p * c->n_vocab, lr, c->n_vocab),
               2e-3);
        if (p >= T_PROMPT) {
            /* tokens[p] came from float logits at p-1; the double ref for
             * p-1 is the last row of a p-token forward */
            llm_ref_forward(e, tokens, p, lr);
            int rr = 0;
            for (int i = 1; i < c->n_vocab; i++)
                if (lr[i] > lr[rr])
                    rr = i;
            snprintf(lbl, sizeof(lbl), "token pos %d vs ref argmax", p);
            ocheck(lbl, tokens[p] == rr || (float)lr[tokens[p]] == (float)lr[rr]);
        }
    }
    printf("sequence:");
    for (int p = 0; p < T; p++)
        printf(" %d", tokens[p]);
    printf("\n");
    for (int p = 0; p < T; p++) {
        llm_batch(e, tokens, p + 1, lb);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "batch==incr pos %d", p);
        double m = 0;
        for (int i = 0; i < c->n_vocab; i++) {
            double d = fabs((double)lb[i] - li[(size_t)p * c->n_vocab + i]);
            if (d > m)
                m = d;
        }
        report(lbl, m, 1e-5);
    }
    /* the two-token speculative step must match two incremental steps */
    float *lp = malloc((size_t)2 * c->n_vocab * 4);
    /* a stateful model (qwen35) continues from the recurrent state the steps
     * before left, so positions 0..p-1 are replayed ahead of a step at p */
    int stateful = strcmp(llm_arch(e), "qwen35") == 0;
    int multi = 1;
    for (int p = 0; p + 1 < T; p++) {
        if (stateful)
            replay_prefix(e, tokens, p);
        if (llm_pair(e, tokens[p], tokens[p + 1], p, lp) != 0) {
            printf("  (multi-token steps unsupported: pair/triple skipped)\n");
            multi = 0;
            break;
        }
        char lbl[64];
        double m = 0;
        for (int col = 0; col < 2; col++) {
            snprintf(lbl, sizeof(lbl), "pair==incr pos %d col %d", p, col);
            m = 0;
            for (int i = 0; i < c->n_vocab; i++) {
                double d = fabs((double)lp[(size_t)col * c->n_vocab + i] -
                                li[(size_t)(p + col) * c->n_vocab + i]);
                if (d > m)
                    m = d;
            }
            report(lbl, m, 1e-5);
        }
    }
    free(lp);
    /* the three-token speculative step must match three incremental steps
     * (always checked on stateful models: their rollback builds on it) */
    if (multi && (stateful ||
                  (getenv("LLM_SPEC_K") && atoi(getenv("LLM_SPEC_K")) >= 2))) {
        float *lt = malloc((size_t)3 * c->n_vocab * 4);
        for (int p = 0; p + 2 < T; p++) {
            if (stateful)
                replay_prefix(e, tokens, p);
            llm_triple(e, tokens[p], tokens[p + 1], tokens[p + 2], p, lt);
            for (int col = 0; col < 3; col++) {
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "triple==incr pos %d col %d", p, col);
                double m = 0;
                for (int i = 0; i < c->n_vocab; i++) {
                    double d = fabs((double)lt[(size_t)col * c->n_vocab + i] -
                                    li[(size_t)(p + col) * c->n_vocab + i]);
                    if (d > m) m = d;
                }
                report(lbl, m, 1e-5);
            }
        }
        free(lt);
    }
    /* rollback: after a three-token step at p, keep its first n tokens and
     * step on; the step at p+n must see the state of n tokens, not three */
    if (multi && stateful) {
        float *lt = malloc((size_t)3 * c->n_vocab * 4);
        for (int p = 0; p + 2 < T; p++)
            for (int n = 1; n <= 3 && p + n < T; n++) {
                replay_prefix(e, tokens, p);
                llm_triple(e, tokens[p], tokens[p + 1], tokens[p + 2], p, lt);
                int rc = llm_keep(e, n);
                llm_step(e, tokens[p + n], p + n, lb);
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "keep %d of 3 at pos %d, step on", n, p);
                double m = rc == 0 ? 0 : 1e9;
                for (int i = 0; i < c->n_vocab; i++) {
                    double d = fabs((double)lb[i] -
                                    li[(size_t)(p + n) * c->n_vocab + i]);
                    if (d > m) m = d;
                }
                report(lbl, m, 1e-5);
            }
        ocheck("keep refused without a multi-token step",
               llm_keep(e, 1) == -1);
        free(lt);
    }
    int want = argmaxf(li + (size_t)(T_PROMPT - 1) * c->n_vocab, c->n_vocab);
    int got = -1, ngot = 0;
    llm_params gp = { 0 };
    gp.max_tokens = 1;
    gp.out_ids = &got;
    gp.n_out_ids = &ngot;
    gp.out_ids_cap = 1;
    llm_stats gs;
    int grc = llm_generate_ids(e, tokens, T_PROMPT, &gp, &gs);
    const float *gl = li + (size_t)(T_PROMPT - 1) * c->n_vocab;
    ocheck("greedy generate~=logits argmax", grc == 0 && ngot == 1 &&
           got >= 0 && got < c->n_vocab && gl[got] >= gl[want] - 2e-3f);
    free(li); free(lr); free(lb);
    return 1;
}

/* route_topk unit checks (no model needed): tie-break, top-k order, renorm
 * and the llama.cpp weight-sum floor */
static void run_q4e_route_checks(void)
{
    printf("== qwen4exp route_topk unit checks ==\n");
    int ids[8];
    float w[8];
    /* all logits equal: lowest ids win the ties, uniform renorm */
    float lg[16];
    for (int i = 0; i < 16; i++)
        lg[i] = 0.5f;
    llm_q4e_route_topk(lg, 16, 8, ids, w);
    int ok = 1;
    float ws = 0;
    for (int j = 0; j < 8; j++) {
        ok = ok && ids[j] == j && fabsf(w[j] - 0.125f) < 1e-6f;
        ws += w[j];
    }
    ocheck("route_topk ties: lowest ids, uniform weights",
           ok && fabsf(ws - 1.0f) < 1e-5f);
    /* a tie at the top and a clear third: order by prob, tie by index */
    float lg2[6] = { 1.0f, 3.0f, 3.0f, 2.0f, -1.0f, 0.0f };
    llm_q4e_route_topk(lg2, 6, 3, ids, w);
    ocheck("route_topk tie-break and order",
           ids[0] == 1 && ids[1] == 2 && ids[2] == 3);
    /* distinct logits: ids sorted by logit, weights = softmax renorm */
    float lg3[10] = { 0.3f, -1.2f, 2.5f, 0.1f, 1.7f,
                      -0.4f, 0.9f, 2.5f, -2.0f, 0.6f };
    llm_q4e_route_topk(lg3, 10, 4, ids, w);
    int want[4] = { 2, 7, 4, 6 };   /* 2.5 ties 2.5: id 2 first */
    double mx = 2.5, sum = 0, ps[10], selsum = 0;
    for (int i = 0; i < 10; i++) {
        ps[i] = exp((double)lg3[i] - mx);
        sum += ps[i];
    }
    for (int j = 0; j < 4; j++)
        selsum += ps[want[j]] / sum;
    ok = 1;
    ws = 0;
    for (int j = 0; j < 4; j++) {
        ok = ok && ids[j] == want[j] &&
             fabs((double)w[j] - ps[want[j]] / sum / selsum) < 1e-5;
        ws += w[j];
    }
    ocheck("route_topk selection and renorm vs double",
           ok && fabsf(ws - 1.0f) < 1e-5f);
    /* the sum floor: 200000 equal experts give a top-8 sum of 4e-5, below
     * the 6.1035e-5 clamp, so the weights renorm to less than 1 */
    int ne = 200000;
    float *big = calloc((size_t)ne, 4);
    if (!big) {
        ocheck("route_topk renorm sum floor (oom)", 0);
        return;
    }
    llm_q4e_route_topk(big, ne, 8, ids, w);
    float expect = (1.0f / (float)ne) / 6.103515625e-5f;
    ok = 1;
    ws = 0;
    for (int j = 0; j < 8; j++) {
        ok = ok && ids[j] == j && fabsf(w[j] - expect) < 1e-6f;
        ws += w[j];
    }
    ocheck("route_topk renorm sum floor",
           ok && fabsf(ws - 8.0f * expect) < 1e-5f && ws < 0.9f);
    free(big);
}

/* float-float max abs diff (the identity / mutation comparisons) */
static double fdiff(const float *a, const float *b, int n)
{
    double m = 0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m)
            m = d;
    }
    return m;
}

/* qwen4exp indexer unit checks (no model needed): selection order and its
 * mutation-sensitive properties (tie-break -> lower block index, tail
 * newest-first, the 8 forced recency blocks and their cap), and block
 * pooling (mean of RAW keys -> k-norm -> rope at the block FIRST position;
 * pooling at the last position or pre-norming the raw keys must differ) */
static void run_q4e_idx_checks(void)
{
    printf("== qwen4exp indexer selection / pooling unit checks ==\n");
    int cells[128], n_sel, ok;
    /* all scores tie: the top blocks are the lowest indices; the recency
     * blocks follow newest-first (a >= tie-break mutation flips both) */
    float sc[20];
    for (int i = 0; i < 20; i++)
        sc[i] = 1.0f;
    llm_q4e_idx_select(sc, 10, 4, 8, 40, cells, &n_sel);
    ok = n_sel == 40;
    for (int j = 0; j < 8 && ok; j++)
        ok = cells[j] == j;                       /* blocks 0,1 */
    for (int b = 0; b < 8 && ok; b++)
        for (int j = 0; j < 4 && ok; j++)
            ok = cells[8 + b * 4 + j] == (9 - b) * 4 + j;
    ocheck("idx select ties: lowest blocks, recency newest-first", ok);
    /* distinct scores with a tie at the top: order by score, tie by index */
    float sc2[6] = { 0.1f, 5.0f, 2.0f, 5.0f, -1.0f, 3.0f };
    llm_q4e_idx_select(sc2, 6, 4, 8, 24, cells, &n_sel);
    ok = n_sel == 24 && cells[0] == 4 && cells[4] == 12;  /* blocks 1,3 */
    int want2[16] = { 20, 21, 22, 23, 16, 17, 18, 19,
                      8, 9, 10, 11, 0, 1, 2, 3 };        /* blocks 5,4,2,0 */
    for (int j = 0; j < 16 && ok; j++)
        ok = cells[8 + j] == want2[j];
    ocheck("idx select score order and tie-break", ok);
    /* the incomplete tail rides newest-first right after the top blocks */
    llm_q4e_idx_select(sc2, 6, 4, 8, 26, cells, &n_sel);
    ok = n_sel == 26 && cells[8] == 25 && cells[9] == 24 &&
         cells[10] == 20;
    ocheck("idx select tail newest-first", ok);
    /* recency cap: 20 blocks, top_k=4 keeps block 0 plus exactly the 8
     * newest (19..12); block 11 must NOT be forced in */
    float sc3[20];
    for (int i = 0; i < 20; i++)
        sc3[i] = i == 0 ? 9.0f : 0.0f;
    llm_q4e_idx_select(sc3, 20, 4, 4, 80, cells, &n_sel);
    ok = n_sel == 36 && cells[0] == 0 && cells[4] == 76 &&
         cells[32] == 48;
    for (int j = 0; j < n_sel && ok; j++)
        ok = cells[j] < 44 || cells[j] >= 48;     /* block 11 absent */
    ocheck("idx select recency cap 8 newest blocks", ok);
    /* the newest blocks are forced even with the worst scores */
    float sc4[10];
    for (int i = 0; i < 10; i++)
        sc4[i] = i < 6 ? 100.0f - i : -100.0f;
    llm_q4e_idx_select(sc4, 10, 4, 8, 40, cells, &n_sel);
    ok = n_sel == 40 && cells[8] == 36 && cells[12] == 32 &&
         cells[16] == 28 && cells[20] == 24;      /* blocks 9,8,7,6 */
    ocheck("idx select recency forced despite worst scores", ok);
    /* pooling: mean of the RAW keys -> k-norm RMSnorm -> rope at the
     * block's FIRST position, vs an independent double computation */
    enum { D = 8, KP = 4, ROT = 4 };
    float raw[KP * D], kn[D], out[D], out2[D];
    for (int j = 0; j < KP; j++)
        for (int i = 0; i < D; i++)
            raw[j * D + i] = (j + 1) * 0.25f + i * 0.125f - 0.5f;
    for (int i = 0; i < D; i++)
        kn[i] = 1.0f + 0.1f * i;
    llm_q4e_idx_pool(raw, kn, out, D, KP, 8, ROT, 10000.0f, 1e-6f);
    double mean[D], v[D], ss = 0;
    for (int i = 0; i < D; i++) {
        double m = 0;
        for (int j = 0; j < KP; j++)
            m += raw[j * D + i];
        mean[i] = m / KP;
        ss += mean[i] * mean[i];
    }
    double inv = 1.0 / sqrt(ss / D + 1e-6);
    for (int i = 0; i < D; i++)
        v[i] = mean[i] * inv * kn[i];
    for (int j = 0; j < ROT / 2; j++) {
        double ang = 8.0 * pow(10000.0, -2.0 * j / ROT);
        double c = cos(ang), s = sin(ang);
        double x0 = v[j], x1 = v[j + ROT / 2];
        v[j] = x0 * c - x1 * s;
        v[j + ROT / 2] = x0 * s + x1 * c;
    }
    double m = 0;
    for (int i = 0; i < D; i++) {
        double d = fabs((double)out[i] - v[i]);
        if (d > m)
            m = d;
    }
    report("idx pool mean->norm->rope vs double", m, 1e-5);
    /* mutation: rope at the block's LAST member position must differ */
    llm_q4e_idx_pool(raw, kn, out2, D, KP, 11, ROT, 10000.0f, 1e-6f);
    ocheck("idx pool rope position sensitive (first != last)",
           fdiff(out, out2, D) > 1e-4);
    /* mutation: pre-norming each raw key before the mean must differ */
    float preri[KP * D];
    for (int j = 0; j < KP; j++) {
        double s2 = 0;
        for (int i = 0; i < D; i++)
            s2 += (double)raw[j * D + i] * raw[j * D + i];
        double iv = 1.0 / sqrt(s2 / D + 1e-6);
        for (int i = 0; i < D; i++)
            preri[j * D + i] = (float)(raw[j * D + i] * iv * kn[i]);
    }
    llm_q4e_idx_pool(preri, kn, out2, D, KP, 8, ROT, 10000.0f, 1e-6f);
    ocheck("idx pool pools RAW keys (pre-norm mutation differs)",
           fdiff(out, out2, D) > 1e-4);
}

/* qwen4exp PLE n-gram unit checks (no model needed).  The row-index goldens
 * below were generated by calling q4o::ple_context / q4o::ple_rows (spark
 * engine/src/ple.cpp, linked from libq4o.a) over these histories: config A
 * is the synthetic model's (ngram 3, 2 heads/gram, eos 1, small primes),
 * config B exercises uint64 wraparound (64-bit multipliers, tokens up to
 * 2^20, non-power-of-2 vocab sizes) and EOS / missing-predecessor cuts. */
/* ple_ga: 32 histories, ngram 3 heads 4 (q4o ple.cpp golden) */
static const int32_t ple_ga_hist[32][3] = {
    {0, 126, -1},
    {122, 161, 93},
    {43, 267, -1},
    {216, 244, 113},
    {292, 236, 256},
    {154, 289, 95},
    {51, 130, 156},
    {1, 10, 243},
    {43, 235, 168},
    {63, 100, 196},
    {253, 125, 66},
    {244, 181, 125},
    {266, 21, -1},
    {1, 1, 246},
    {0, 40, 289},
    {216, -1, 115},
    {12, 286, 27},
    {109, -1, 243},
    {216, 132, 166},
    {106, 291, 298},
    {1, 208, 211},
    {6, 1, 191},
    {149, 132, 214},
    {1, 242, 289},
    {105, 197, -1},
    {132, 29, 16},
    {283, 229, -1},
    {96, 111, -1},
    {249, 48, 137},
    {97, 188, 292},
    {15, 81, 173},
    {220, 208, 207},
};
static const uint32_t ple_ga_rows[32][4] = {
    {62u, 126u, 155u, 219u},
    {47u, 111u, 158u, 222u},
    {42u, 106u, 143u, 207u},
    {60u, 124u, 169u, 233u},
    {0u, 64u, 128u, 192u},
    {15u, 79u, 180u, 244u},
    {27u, 91u, 151u, 215u},
    {9u, 73u, 150u, 214u},
    {10u, 74u, 130u, 194u},
    {25u, 89u, 141u, 205u},
    {42u, 106u, 160u, 224u},
    {9u, 73u, 152u, 216u},
    {43u, 107u, 142u, 206u},
    {34u, 98u, 135u, 199u},
    {40u, 104u, 173u, 237u},
    {41u, 105u, 140u, 204u},
    {58u, 122u, 157u, 221u},
    {38u, 102u, 131u, 195u},
    {12u, 76u, 178u, 242u},
    {61u, 125u, 175u, 239u},
    {19u, 83u, 172u, 236u},
    {51u, 115u, 150u, 214u},
    {59u, 123u, 149u, 213u},
    {49u, 113u, 180u, 244u},
    {30u, 94u, 187u, 251u},
    {49u, 113u, 161u, 225u},
    {20u, 84u, 177u, 241u},
    {47u, 111u, 138u, 202u},
    {27u, 91u, 150u, 214u},
    {31u, 95u, 171u, 235u},
    {28u, 92u, 157u, 221u},
    {4u, 68u, 175u, 239u},
};
/* ple_gb: 32 histories, ngram 4 heads 9 (q4o ple.cpp golden) */
static const int32_t ple_gb_hist[32][4] = {
    {624048, 90470, 425493, -1},
    {685511, 2, 2, -1},
    {493866, 2, 487449, 404691},
    {167951, 166242, 697582, 767389},
    {353258, 1003567, 2, -1},
    {1039213, 792084, 773666, 467888},
    {720526, -1, -1, 2},
    {359040, 590070, 607699, 875548},
    {2, 734588, 13300, 651077},
    {713703, -1, 121761, 567808},
    {64005, 235876, 295405, 329298},
    {2, 576974, 938796, -1},
    {823320, -1, 145138, -1},
    {496694, 526340, 1041428, 206517},
    {741520, 20567, 734372, 304776},
    {126044, 282858, -1, 516037},
    {1017870, -1, -1, 802288},
    {471384, 556706, 554106, 377550},
    {333616, 110670, 660624, 346721},
    {130505, 666442, 960313, -1},
    {258711, 2, 704010, 1010940},
    {16462, 144644, 350677, 911178},
    {172771, 920137, 605872, 944863},
    {899977, -1, 100334, 578302},
    {574644, 262104, 359460, 961835},
    {951833, 2, -1, 474411},
    {100522, -1, 790532, 639232},
    {625309, -1, 657687, -1},
    {930662, 2, -1, 710527},
    {198583, 2, 497511, 765295},
    {564614, -1, -1, 2},
    {462854, 249858, -1, -1},
};
static const uint32_t ple_gb_rows[32][9] = {
    {106u, 1771u, 2775u, 5172u, 9268u, 15771u, 16129u, 38262u, 103798u},
    {637u, 1048u, 2970u, 5132u, 9228u, 15799u, 16486u, 46542u, 112078u},
    {524u, 1214u, 2745u, 6379u, 14571u, 15510u, 16157u, 74413u, 107181u},
    {165u, 1711u, 2514u, 4936u, 9032u, 15596u, 15942u, 38817u, 104353u},
    {739u, 1679u, 2432u, 5646u, 13838u, 15709u, 16311u, 67420u, 100188u},
    {557u, 1019u, 2986u, 4764u, 12956u, 15524u, 16018u, 23732u, 89268u},
    {752u, 1135u, 2821u, 6295u, 10391u, 15717u, 15998u, 69857u, 102625u},
    {826u, 1980u, 2359u, 4126u, 12318u, 15455u, 16411u, 21338u, 86874u},
    {886u, 1845u, 2363u, 3335u, 11527u, 15370u, 16500u, 23914u, 89450u},
    {325u, 1927u, 2874u, 3180u, 11372u, 15798u, 16318u, 77102u, 109870u},
    {429u, 1543u, 2946u, 5885u, 9981u, 15816u, 16587u, 51035u, 83803u},
    {272u, 1666u, 2181u, 4417u, 12609u, 15463u, 16109u, 51847u, 84615u},
    {398u, 1921u, 2867u, 4193u, 12385u, 15389u, 16076u, 18727u, 84263u},
    {50u, 1897u, 2335u, 6643u, 14835u, 15338u, 16360u, 66734u, 99502u},
    {697u, 1067u, 2006u, 5978u, 10074u, 15336u, 16354u, 56810u, 89578u},
    {42u, 1485u, 2439u, 4629u, 8725u, 15591u, 16256u, 56163u, 88931u},
    {544u, 1756u, 2949u, 4119u, 12311u, 15585u, 16561u, 51553u, 84321u},
    {262u, 1129u, 2451u, 3385u, 11577u, 15600u, 15866u, 67995u, 100763u},
    {658u, 1766u, 2223u, 4287u, 12479u, 15656u, 16087u, 50758u, 83526u},
    {211u, 1879u, 2168u, 4007u, 12199u, 15819u, 16256u, 61425u, 94193u},
    {165u, 1518u, 2250u, 6876u, 10972u, 15435u, 16401u, 46238u, 111774u},
    {930u, 1249u, 2599u, 5956u, 10052u, 15458u, 15883u, 63422u, 96190u},
    {168u, 1391u, 2789u, 4597u, 12789u, 15313u, 16248u, 61674u, 94442u},
    {947u, 1242u, 2160u, 5918u, 14110u, 15644u, 15833u, 67692u, 100460u},
    {532u, 1322u, 2361u, 5685u, 9781u, 15785u, 16474u, 56478u, 89246u},
    {867u, 1948u, 2656u, 5422u, 13614u, 15636u, 16386u, 42620u, 108156u},
    {660u, 1552u, 2873u, 5227u, 9323u, 15521u, 16106u, 79149u, 111917u},
    {423u, 1346u, 2124u, 7002u, 11098u, 15648u, 16354u, 21536u, 87072u},
    {856u, 1474u, 2445u, 5631u, 13823u, 15579u, 16118u, 75721u, 108489u},
    {541u, 1789u, 2154u, 3900u, 7996u, 15675u, 16123u, 32894u, 98430u},
    {232u, 1138u, 2349u, 4703u, 12895u, 15329u, 16224u, 60201u, 92969u},
    {888u, 1297u, 2733u, 6367u, 10463u, 15404u, 15829u, 53929u, 86697u},
};

static void run_q4e_ple_checks(void)
{
    printf("== qwen4exp PLE n-gram hash / dilated conv unit checks ==\n");
    uint32_t ctx[8], rows[64];
    /* config A: the synthetic model's hash config, goldens from q4o */
    const uint64_t ma[3] = { 1000003, 1000033, 1000037 };
    const uint64_t oa[4] = { 0, 64, 128, 192 };
    const uint64_t va[4] = { 64, 64, 64, 64 };
    int ok = 1;
    for (int i = 0; i < 32 && ok; i++) {
        llm_q4e_ple_context(3, 1, ple_ga_hist[i], ctx);
        llm_q4e_ple_rows(3, 2, ma, oa, va, ctx, rows);
        for (int h = 0; h < 4 && ok; h++)
            ok = rows[h] == ple_ga_rows[i][h];
    }
    ocheck("ple_rows hash == q4o (ngram 3, EOS cut, missing preds)", ok);
    /* config B: 64-bit multipliers wrap uint64, mixed vocab sizes */
    const uint64_t mb[4] = { 0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full,
                             0x165667B19E3779F9ull, 0x85EBCA77C2B2AE63ull };
    const uint64_t ob[9] = { 0, 1000, 1997, 3021, 7117, 15309, 15820,
                             16597, 82133 };
    const uint64_t vb[9] = { 1000, 997, 1024, 4096, 8192, 511, 777,
                             65536, 32768 };
    ok = 1;
    for (int i = 0; i < 32 && ok; i++) {
        llm_q4e_ple_context(4, 2, ple_gb_hist[i], ctx);
        llm_q4e_ple_rows(4, 3, mb, ob, vb, ctx, rows);
        for (int h = 0; h < 9 && ok; h++)
            ok = rows[h] == ple_gb_rows[i][h];
    }
    ocheck("ple_rows hash == q4o (uint64 wrap, ngram 4, 9 heads)", ok);
    /* context semantics: the token's own EOS does not cut its context; a
     * missing predecessor reads as EOS from there on */
    int32_t h1[3] = { 1, 7, 8 }, h2[3] = { 5, -1, 9 }, h3[3] = { 5, 1, 9 };
    llm_q4e_ple_context(3, 1, h1, ctx);
    ok = ctx[0] == 1 && ctx[1] == 7 && ctx[2] == 8;
    llm_q4e_ple_context(3, 1, h2, ctx);
    ok = ok && ctx[0] == 5 && ctx[1] == 1 && ctx[2] == 1;
    llm_q4e_ple_context(3, 1, h3, ctx);
    ok = ok && ctx[0] == 5 && ctx[1] == 1 && ctx[2] == 1;
    ocheck("ple_context EOS cut semantics", ok);
    /* dilated depthwise conv + SiLU vs an independent double computation,
     * including the window shift (oldest column drops, normed appends) */
    enum { CH = 4, KK = 3, DIL = 3, HH = (KK - 1) * DIL };
    float cw[CH * KK], nx[CH], win[CH * HH], out[CH], keep[CH * HH];
    for (int c = 0; c < CH; c++) {
        nx[c] = 0.3f * c - 0.45f;
        for (int k = 0; k < KK; k++)
            cw[c * KK + k] = 0.2f * (k + 1) - 0.15f * c;
        for (int j = 0; j < HH; j++)
            win[c * HH + j] = 0.1f * j - 0.05f * c + 0.02f;
    }
    memcpy(keep, win, sizeof(win));
    llm_q4e_ple_conv(cw, nx, win, CH, KK, DIL, out);
    double m = 0;
    ok = 1;
    for (int c = 0; c < CH; c++) {
        double sum = 0;
        for (int k = 0; k < KK; k++) {
            int j = HH - (KK - 1 - k) * DIL;
            sum += cw[c * KK + k] *
                   (j == HH ? nx[c] : keep[c * HH + j]);
        }
        double want = sum / (1.0 + exp(-sum));
        double d = fabs((double)out[c] - want);
        if (d > m)
            m = d;
        for (int j = 0; j + 1 < HH && ok; j++)
            ok = win[c * HH + j] == keep[c * HH + j + 1];
        ok = ok && win[c * HH + HH - 1] == nx[c];
    }
    report("ple dilated conv + shift vs double", m, 1e-5);
    ocheck("ple conv window shifts one column, appends normed", ok);
    /* mutation: dilation 1 reads different columns and must differ */
    float win1[CH * (KK - 1)], out1[CH];
    for (int c = 0; c < CH; c++)
        for (int j = 0; j < KK - 1; j++)
            win1[c * (KK - 1) + j] = keep[c * HH + j];
    llm_q4e_ple_conv(cw, nx, win1, CH, KK, 1, out1);
    ocheck("ple conv dilation sensitive (dil 3 != dil 1)",
           fdiff(out, out1, CH) > 1e-4);
    /* mutation: a zeroed history must differ from the primed window */
    float win0[CH * HH], out0[CH];
    memset(win0, 0, sizeof(win0));
    llm_q4e_ple_conv(cw, nx, win0, CH, KK, DIL, out0);
    ocheck("ple conv history sensitive (zeroed != primed)",
           fdiff(out, out0, CH) > 1e-4);
}

/* qwen4exp: per-token logits vs the double reference (now including the
 * MoE mixture: router top-k, routed experts, shared expert, and the PLE
 * n-gram gather / gated value / dilated conv from the external shard),
 * batch==incr, pair==incr (the per-token graph makes multi-token steps
 * exact, the PLE conv window carries across incremental steps) and greedy
 * generation.  This short sequence stays in the indexer's identity regime
 * (top_k=2048); tokens[0]=1 is the PLE EOS, so the early contexts exercise
 * the EOS cut.  The PLE-off A/B replay proves the n-gram path is live. */
/* qwen4exp expert hot-cache pool (q4o expert_pool.cpp / prefetch.cpp): the
 * encapsulation gate (pool ON == OFF BIT-identical logits, since the MoE
 * weighted sum stays in canonical routing order via reduce_order even though
 * experts are staged resident-first), a small-pool eviction stress, and a
 * hit-rate sanity check (warm pool hits > cold).  The double reference stays
 * pool-independent, so ON == OFF == double ref. */
static void run_q4e_pool_checks(llm_engine *e, const int *tokens, int T)
{
    const llm_cfg *c = llm_config(e);
    int V = c->n_vocab;
    printf("== qwen4exp expert pool: ON==OFF encapsulation + eviction + hits ==\n");
    float *off = malloc((size_t)T * V * 4);
    float *on = malloc((size_t)T * V * 4);
    float *st = malloc((size_t)T * V * 4);
    double *lr = malloc((size_t)V * 8);
    if (!off || !on || !st || !lr)
        exit(1);
    /* OFF baseline: the per-token GGUF read path (no pool, no prefetch) */
    llm_q4e_pool_set(0, 8.0, 0);
    ocheck("q4e pool OFF disabled", !llm_q4e_pool_enabled());
    for (int p = 0; p < T; p++)
        llm_step(e, tokens[p], p, off + (size_t)p * V);
    /* ON generous pool: hot experts resident, staged resident-first */
    llm_q4e_pool_set(128, 8.0, 2);
    ocheck("q4e pool ON enabled", llm_q4e_pool_enabled());
    llm_q4e_pool_reset_stats();
    for (int p = 0; p < T; p++)
        llm_step(e, tokens[p], p, on + (size_t)p * V);
    double m = 0;
    for (int p = 0; p < T; p++) {
        double d = fdiff(on + (size_t)p * V, off + (size_t)p * V, V);
        if (d > m) m = d;
    }
    ocheck("q4e pool ON==OFF bit-identical (encapsulation)", m == 0.0);
    uint64_t hits, misses, ev, rej, ins, ph, bu, bc;
    llm_q4e_pool_stats(&hits, &misses, &ev, &rej, &ins, &ph, &bu, &bc);
    printf("  pool ON: hits=%llu misses=%llu evict=%llu rejected=%llu "
           "inserts=%llu prewarm_hits=%llu used=%lluKiB cap=%lluKiB\n",
           (unsigned long long)hits, (unsigned long long)misses,
           (unsigned long long)ev, (unsigned long long)rej,
           (unsigned long long)ins, (unsigned long long)ph,
           (unsigned long long)(bu >> 10), (unsigned long long)(bc >> 10));
    ocheck("q4e pool warm hits > 0", hits > 0);
    /* ON vs the pool-independent double reference at the last position */
    llm_ref_forward(e, tokens, T, lr);
    report("q4e pool ON logits vs double ref",
           max_diff(on + (size_t)(T - 1) * V, lr, V), 2e-3);
    /* small-pool eviction stress: a tiny arena forces misses/evictions/
     * rejects, yet the canonical reduction keeps the output identical */
    llm_q4e_pool_set(1, 1.0, 0);
    llm_q4e_pool_reset_stats();
    for (int p = 0; p < T; p++)
        llm_step(e, tokens[p], p, st + (size_t)p * V);
    m = 0;
    for (int p = 0; p < T; p++) {
        double d = fdiff(st + (size_t)p * V, off + (size_t)p * V, V);
        if (d > m) m = d;
    }
    ocheck("q4e small-pool stress==OFF bit-identical", m == 0.0);
    llm_q4e_pool_stats(&hits, &misses, &ev, &rej, &ins, &ph, &bu, &bc);
    printf("  pool stress: hits=%llu misses=%llu evict=%llu rejected=%llu\n",
           (unsigned long long)hits, (unsigned long long)misses,
           (unsigned long long)ev, (unsigned long long)rej);
    ocheck("q4e small-pool eviction stress exercised", ev + rej > 0);
    /* hit-rate sanity: cold first token vs the warm continuation */
    llm_q4e_pool_set(128, 8.0, 2);
    llm_q4e_pool_clear();
    llm_q4e_pool_reset_stats();
    llm_step(e, tokens[0], 0, NULL);
    uint64_t ch, cm;
    llm_q4e_pool_stats(&ch, &cm, NULL, NULL, NULL, NULL, NULL, NULL);
    for (int p = 1; p < T; p++)
        llm_step(e, tokens[p], p, NULL);
    uint64_t wh, wm;
    llm_q4e_pool_stats(&wh, &wm, NULL, NULL, NULL, NULL, NULL, NULL);
    printf("  pool hit-rate: cold hits=%llu misses=%llu | "
           "warm hits=%llu misses=%llu\n",
           (unsigned long long)ch, (unsigned long long)cm,
           (unsigned long long)wh, (unsigned long long)wm);
    ocheck("q4e warm hits > cold hits", wh > ch);
    /* restore the default OFF path for any later checks */
    llm_q4e_pool_set(0, 8.0, 0);
    free(off); free(on); free(st); free(lr);
}

/* stage-9 i-quant GEMV kernel unit checks (no model needed): for EVERY
 * i-quant type the sim twin's on-the-fly dequant dot must equal host
 * dequant (iquant.c) followed by the sequential F32 dot BIT-EXACTLY --
 * same dequant math, same FP order.  2000 random single-block rows per
 * type plus a 4-block row (super-block stride + cross-block accumulation). */
#ifdef KUDA_SIM
static float iq_row_dot(uint32_t t, const uint8_t *row, const float *x, int nb)
{
    switch (t) {
    case GGML_TYPE_IQ2_XXS:
        return iq2xxs_row_dot_sim(row, x, nb, ggml_iq2xxs_grid(),
                                  ggml_ksigns_iq2xs());
    case GGML_TYPE_IQ2_XS:
        return iq2xs_row_dot_sim(row, x, nb, ggml_iq2xs_grid(),
                                 ggml_ksigns_iq2xs());
    case GGML_TYPE_IQ2_S:
        return iq2s_row_dot_sim(row, x, nb, ggml_iq2s_grid());
    case GGML_TYPE_IQ3_XXS:
        return iq3xxs_row_dot_sim(row, x, nb, ggml_iq3xxs_grid(),
                                  ggml_ksigns_iq2xs());
    case GGML_TYPE_IQ3_S:
        return iq3s_row_dot_sim(row, x, nb, ggml_iq3s_grid());
    case GGML_TYPE_IQ1_S:
        return iq1s_row_dot_sim(row, x, nb, ggml_iq1s_grid());
    case GGML_TYPE_IQ1_M:
        return iq1m_row_dot_sim(row, x, nb, ggml_iq1s_grid());
    case GGML_TYPE_IQ4_XS:
        return iq4xs_row_dot_sim(row, x, nb, ggml_kvalues_iq4nl());
    case GGML_TYPE_IQ4_NL:
        return iq4nl_row_dot_sim(row, x, nb, ggml_kvalues_iq4nl());
    }
    return 0.0f;
}

/* one pseudo-random block with a sane f16 d (IQ1_M: pin the scale-word
 * top nibbles that reassemble d, see syn4e_write) */
static void iq_rand_block(uint32_t t, uint8_t *blk, uint32_t tsz)
{
    for (uint32_t j = 0; j < tsz; j++)
        blk[j] = rbyte();
    uint16_t d = f2h(0.004f + (frand() + 0.5f) * 0.004f);
    if (t == GGML_TYPE_IQ1_M) {
        blk[49] = (uint8_t)((blk[49] & 0x0F) | ((d & 0xF) << 4));
        blk[51] = (uint8_t)((blk[51] & 0x0F) | (((d >> 4) & 0xF) << 4));
        blk[53] = (uint8_t)((blk[53] & 0x0F) | (((d >> 8) & 0xF) << 4));
        blk[55] = (uint8_t)((blk[55] & 0x0F) | (((d >> 12) & 0xF) << 4));
    } else {
        memcpy(blk, &d, 2);
    }
}
#endif

static void run_q4e_iq_gemv_checks(void)
{
#ifdef KUDA_SIM
    static const uint32_t types[] = {
        GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
        GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S,
        GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL
    };
    float x[1024], frow[1024];
    for (int k = 0; k < 1024; k++)
        x[k] = frand();
    for (unsigned ti = 0; ti < sizeof(types) / sizeof(types[0]); ti++) {
        uint32_t t = types[ti];
        uint32_t bs = ggml_block_size(t), ts = ggml_type_size(t);
        uint8_t blk[4 * 136];   /* largest block: IQ4_XS, 136 B */
        int exact = 1;
        for (int r = 0; r < 2000 && exact; r++) {
            iq_rand_block(t, blk, ts);
            if (ggml_dequantize(t, blk, frow, bs)) {
                exact = 0;
                break;
            }
            float acc = 0.0f;
            for (uint32_t k = 0; k < bs; k++)
                acc += frow[k] * x[k];
            if (iq_row_dot(t, blk, x, 1) != acc)
                exact = 0;
        }
        /* a 4-block row: block stride and the cross-block acc chain */
        for (int b = 0; b < 4; b++)
            iq_rand_block(t, blk + (size_t)b * ts, ts);
        if (ggml_dequantize(t, blk, frow, 4 * bs))
            exact = 0;
        float acc = 0.0f;
        for (uint32_t k = 0; k < 4 * bs; k++)
            acc += frow[k] * x[k];
        if (iq_row_dot(t, blk, x, 4) != acc)
            exact = 0;
        char lbl[96];
        snprintf(lbl, sizeof(lbl),
                 "q4e %s GEMV twin == dequant+F32 dot (bit-exact)",
                 ggml_type_name(t));
        ocheck(lbl, exact);
    }
#endif
}

/* stage-9 group GEMV unit check (no model): iq2s_gemv_group over count
 * matrices at SCATTERED byte offsets in one buffer must equal count
 * single-expert iq2s_gemv launches BIT-EXACTLY -- the q4o matvec_group
 * encapsulation gate (the fused and per-expert kernels must never round
 * differently, or pool/cache state would leak into the FFN result).
 * Non-uniform w_off/x_off and a misaligned base exercise the offset
 * addressing; the sim twins are driven directly through the shim dim3
 * globals, exactly as backend_sim.c drives them. */
static void run_q4e_iq_group_checks(void)
{
#ifdef KUDA_SIM
    const uint8_t *grid = ggml_iq2s_grid();
    int exact = 1;
    for (int round = 0; round < 64 && exact; round++) {
        int count = 1 + (round % 5);          /* 1..5 matrices per group */
        int N = 3, K = 512, nb = K / 256;
        uint8_t W[5 * 3 * 2 * 82 + 64];
        uint32_t w_off[5], x_off[5];
        float x[5 * 512 + 16];
        size_t o = 1;                         /* misaligned: byte-wise reads */
        for (int m = 0; m < count; m++) {
            w_off[m] = (uint32_t)o;
            for (int i = 0; i < N; i++)
                for (int b = 0; b < nb; b++)
                    iq_rand_block(GGML_TYPE_IQ2_S,
                                  W + o + ((size_t)i * nb + b) * 82, 82);
            o += (size_t)N * nb * 82 + 3;     /* non-uniform stride */
            x_off[m] = (uint32_t)((m * 512 + m * 4) * 4);
            for (int k = 0; k < K; k++)
                x[m * 512 + m * 4 + k] = frand();
        }
        float yg[5 * 3], yp[5 * 3];
        memset(yg, 0, sizeof(yg));
        memset(yp, 0, sizeof(yp));
        /* group: ONE launch, grid-stride warps over count*N rows */
        kuda_sim_gridDim.x = kuda_sim_gridDim.y = kuda_sim_gridDim.z = 1;
        kuda_sim_blockIdx.x = kuda_sim_blockIdx.y = kuda_sim_blockIdx.z = 0;
        kuda_sim_blockDim.x = (unsigned)(count * N * 32);
        kuda_sim_blockDim.y = kuda_sim_blockDim.z = 1;
        for (int t = 0; t < count * N * 32; t++) {
            kuda_sim_threadIdx.x = (unsigned)t;
            kuda_sim_threadIdx.y = kuda_sim_threadIdx.z = 0;
            iq2s_gemv_group(W, w_off, x, x_off, yg, N, K, count, grid);
        }
        /* per-expert: one launch per matrix, same rows */
        for (int m = 0; m < count; m++) {
            kuda_sim_blockDim.x = (unsigned)(N * 32);
            for (int t = 0; t < N * 32; t++) {
                kuda_sim_threadIdx.x = (unsigned)t;
                iq2s_gemv(W + w_off[m],
                          (const float *)((const uint8_t *)x + x_off[m]),
                          yp + m * N, N, K, grid);
            }
        }
        if (memcmp(yg, yp, sizeof(float) * (size_t)count * N) != 0)
            exact = 0;
    }
    /* leave the shim indices clean for any later direct twin call */
    memset(&kuda_sim_threadIdx, 0, sizeof(kuda_sim_threadIdx));
    memset(&kuda_sim_blockIdx, 0, sizeof(kuda_sim_blockIdx));
    memset(&kuda_sim_blockDim, 0, sizeof(kuda_sim_blockDim));
    memset(&kuda_sim_gridDim, 0, sizeof(kuda_sim_gridDim));
    ocheck("q4e IQ2_S group GEMV == per-expert (bit-exact)", exact);
#endif
}

/* stage-9 device router unit check (no model): the route_topk sim twin must
 * equal the host q4e_route_topk BIT-EXACTLY (ids AND weights) -- same softmax
 * FP order (float probs / double ascending sum / float inv), same strict->
 * lowest-index tie-break, same renorm + weight-sum floor.  Random, quantized
 * (tie-heavy), uniform and wide-range logits over a spread of n_expert/k
 * exercise the selection.  The twin is driven directly through the shim dim3
 * globals exactly as backend_sim.c drives a WHOLE_LAUNCH kernel. */
#ifdef KUDA_SIM
static void run_q4e_dev_route_checks(void)
{
    int exact = 1;
    int ids_h[16], ids_d[16];
    float w_h[16], w_d[16];
    float lg[256];
    static const struct { int ne, k; } cases[] = {
        { 16, 8 }, { 6, 3 }, { 10, 4 }, { 256, 8 }, { 32, 8 },
        { 1, 1 }, { 2, 2 }, { 5, 3 }, { 64, 16 }, { 128, 8 }
    };
    for (unsigned c = 0; c < sizeof(cases) / sizeof(cases[0]) && exact; c++) {
        int ne = cases[c].ne, k = cases[c].k;
        for (int round = 0; round < 40 && exact; round++) {
            for (int i = 0; i < ne; i++) {
                switch (round % 4) {
                case 0: lg[i] = frand() * 8.0f; break;
                case 1: lg[i] = (float)((int)(frand() * 6.0f)) * 0.5f; break;
                case 2: lg[i] = 0.5f; break;
                default: lg[i] = frand() * 60.0f - 30.0f; break;
                }
            }
            llm_q4e_route_topk(lg, ne, k, ids_h, w_h);
            kuda_sim_gridDim.x = kuda_sim_gridDim.y = kuda_sim_gridDim.z = 1;
            kuda_sim_blockIdx.x = kuda_sim_blockIdx.y = kuda_sim_blockIdx.z = 0;
            kuda_sim_blockDim.x = 32;
            kuda_sim_blockDim.y = kuda_sim_blockDim.z = 1;
            kuda_sim_threadIdx.x = kuda_sim_threadIdx.y =
                kuda_sim_threadIdx.z = 0;
            route_topk(lg, ne, k, ids_d, w_d);
            if (memcmp(ids_h, ids_d, (size_t)k * sizeof(int)) != 0 ||
                memcmp(w_h, w_d, (size_t)k * sizeof(float)) != 0)
                exact = 0;
        }
    }
    memset(&kuda_sim_threadIdx, 0, sizeof(kuda_sim_threadIdx));
    memset(&kuda_sim_blockIdx, 0, sizeof(kuda_sim_blockIdx));
    memset(&kuda_sim_blockDim, 0, sizeof(kuda_sim_blockDim));
    memset(&kuda_sim_gridDim, 0, sizeof(kuda_sim_gridDim));
    ocheck("q4e device route_topk == host (bit-exact ids+weights)", exact);
}

/* stage-9 device indexer unit checks (no model): the idx_pool / idx_scores
 * sim twins must equal the host q4e_idx_pool / q4e_idx_score BIT-EXACTLY
 * (pooled keys, normed+roped query, scores) -- same float mean / double-sum
 * RMSnorm / accumulated-theta rope / relu-dot FP order.  The twins are
 * driven directly through the shim dim3 globals exactly as backend_sim.c
 * drives them (idx_pool per thread, idx_scores WHOLE_LAUNCH). */
static void run_q4e_dev_idx_checks(void)
{
    int exact = 1;
    enum { D = 8, KP = 4, ROT = 4, NB = 3, P0 = 2 };
    float raw[NB * KP * D], kn[D], oh[NB * D], od[(P0 + NB) * D];
    for (int i = 0; i < D; i++)
        kn[i] = 1.0f + 0.1f * i;
    for (int round = 0; round < 40 && exact; round++) {
        for (int i = 0; i < NB * KP * D; i++)
            raw[i] = round % 2 ? frand() * 4.0f
                               : (float)((int)(frand() * 8.0f)) * 0.25f;
        /* host: one block at a time at pos (2+b)*KP; twin: one 3-block
         * launch with p0=2 (thread b pools block 2+b from raw+b*KP*D) */
        for (int b = 0; b < NB; b++)
            llm_q4e_idx_pool(raw + b * KP * D, kn, oh + b * D, D, KP,
                             (2 + b) * KP, ROT, 10000.0f, 1e-6f);
        kuda_sim_gridDim.x = kuda_sim_gridDim.y = kuda_sim_gridDim.z = 1;
        kuda_sim_blockIdx.x = kuda_sim_blockIdx.y = kuda_sim_blockIdx.z = 0;
        kuda_sim_blockDim.x = NB;
        kuda_sim_blockDim.y = kuda_sim_blockDim.z = 1;
        for (int t = 0; t < NB; t++) {
            kuda_sim_threadIdx.x = t;
            kuda_sim_threadIdx.y = kuda_sim_threadIdx.z = 0;
            idx_pool(raw, kn, od, D, KP, ROT, P0, NB, 10000.0f, 1e-6f);
        }
        /* the kernel writes block P0+b at pooled+(P0+b)*D */
        if (memcmp(oh, od + P0 * D, sizeof oh) != 0)
            exact = 0;
        /* single block at p0=0 (the incremental completion launch) */
        llm_q4e_idx_pool(raw, kn, oh, D, KP, 0, ROT, 10000.0f, 1e-6f);
        kuda_sim_blockDim.x = 1;
        kuda_sim_threadIdx.x = 0;
        idx_pool(raw, kn, od, D, KP, ROT, 0, 1, 10000.0f, 1e-6f);
        if (memcmp(oh, od, (size_t)D * 4) != 0)
            exact = 0;
    }
    memset(&kuda_sim_threadIdx, 0, sizeof(kuda_sim_threadIdx));
    memset(&kuda_sim_blockIdx, 0, sizeof(kuda_sim_blockIdx));
    memset(&kuda_sim_blockDim, 0, sizeof(kuda_sim_blockDim));
    memset(&kuda_sim_gridDim, 0, sizeof(kuda_sim_gridDim));
    ocheck("q4e device idx_pool == host (bit-exact pooled keys)", exact);
    /* idx_scores: query norm + rope + scoring over a spread of shapes,
     * positions and block counts; random, quantized (tie-heavy) and
     * wide-range values */
    static const struct { int D, IH, rot; } sc[] = {
        { 8, 2, 4 }, { 64, 4, 16 }, { 128, 4, 32 }, { 32, 8, 32 }
    };
    float *q = malloc(1024 * 4), *qn = malloc(128 * 4);
    float *qoh = malloc(1024 * 4), *qod = malloc(1024 * 4);
    float *pool = malloc(100 * 128 * 4);
    float *sh = malloc(100 * 4), *sd = malloc(100 * 4);
    if (!q || !qn || !qoh || !qod || !pool || !sh || !sd)
        exit(1);
    exact = 1;
    for (unsigned c = 0; c < sizeof(sc) / sizeof(sc[0]) && exact; c++) {
        int d = sc[c].D, ih = sc[c].IH, rot = sc[c].rot;
        float w = 1.0f / sqrtf((float)d);
        for (int round = 0; round < 20 && exact; round++) {
            int n_pool = (int[]){ 1, 5, 33, 100 }[round % 4];
            int pos = (int[]){ 0, 7, 63, 4095 }[round % 4];
            for (int i = 0; i < d * ih; i++)
                q[i] = round % 3 == 0 ? frand() * 8.0f
                    : round % 3 == 1 ? (float)((int)(frand() * 6.0f)) * 0.5f
                                     : frand() * 60.0f - 30.0f;
            for (int i = 0; i < d; i++)
                qn[i] = 1.0f + 0.1f * (i % 8);
            for (int i = 0; i < n_pool * d; i++)
                pool[i] = round % 2 ? frand() * 4.0f : frand() * 0.01f;
            llm_q4e_idx_scores(q, qn, qoh, pool, sh, d, ih, pos, n_pool,
                               rot, 10000.0f, 1e-6f);
            kuda_sim_gridDim.x = kuda_sim_gridDim.y = kuda_sim_gridDim.z = 1;
            kuda_sim_blockIdx.x = kuda_sim_blockIdx.y =
                kuda_sim_blockIdx.z = 0;
            kuda_sim_blockDim.x = 32;
            kuda_sim_blockDim.y = kuda_sim_blockDim.z = 1;
            kuda_sim_threadIdx.x = kuda_sim_threadIdx.y =
                kuda_sim_threadIdx.z = 0;
            idx_scores(q, qn, qod, pool, sd, d, ih, rot, pos, n_pool,
                       10000.0f, 1e-6f, w);
            if (memcmp(sh, sd, (size_t)n_pool * 4) != 0 ||
                memcmp(qoh, qod, (size_t)d * ih * 4) != 0)
                exact = 0;
        }
    }
    memset(&kuda_sim_threadIdx, 0, sizeof(kuda_sim_threadIdx));
    memset(&kuda_sim_blockIdx, 0, sizeof(kuda_sim_blockIdx));
    memset(&kuda_sim_blockDim, 0, sizeof(kuda_sim_blockDim));
    memset(&kuda_sim_gridDim, 0, sizeof(kuda_sim_gridDim));
    ocheck("q4e device idx_scores == host (bit-exact scores + normed q)",
           exact);
    free(q); free(qn); free(qoh); free(qod); free(pool); free(sh); free(sd);
}
#endif

static void run_q4e_checks(llm_engine *e, const char *label, int iq)
{
    const llm_cfg *c = llm_config(e);
    /* group GEMV activity for THIS model/cubin (before any A/B knob) */
    int grp_on = llm_q4e_iq_group_enabled();
    uint64_t grp_c0 = llm_q4e_iq_group_calls();
    /* device-router activity for THIS model/cubin (before any A/B knob) */
    int dr_on = llm_q4e_dev_route_enabled();
    uint64_t dr_c0 = llm_q4e_dev_route_calls();
    /* device-indexer activity for THIS model/cubin (before any A/B knob) */
    int idxd_on = llm_q4e_idx_dev_enabled();
    uint64_t idxd_c0 = llm_q4e_idx_dev_calls();
    printf("== %s: wide-residual + MoE embd=%d L=%d vocab=%d ctx=%d ==\n",
           label, c->n_embd, c->n_layers, c->n_vocab, llm_ctx(e));
    int T = T_SEQ;
    int tokens[T_SEQ];
    tokens[0] = 1; tokens[1] = 5; tokens[2] = 9;
    float *li = malloc((size_t)T * c->n_vocab * 4);
    double *lr = malloc((size_t)c->n_vocab * 8);
    float *lb = malloc((size_t)c->n_vocab * 4);
    for (int p = 0; p < T; p++) {
        if (p >= T_PROMPT)
            tokens[p] = argmaxf(li + (size_t)(p - 1) * c->n_vocab, c->n_vocab);
        llm_step(e, tokens[p], p, li + (size_t)p * c->n_vocab);
        llm_ref_forward(e, tokens, p + 1, lr);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "q4e logits pos %d vs double ref", p);
        report(lbl, max_diff(li + (size_t)p * c->n_vocab, lr, c->n_vocab),
               2e-3);
    }
    printf("sequence:");
    for (int p = 0; p < T; p++)
        printf(" %d", tokens[p]);
    printf("\n");
    for (int p = 0; p < T; p++) {
        llm_batch(e, tokens, p + 1, lb);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "q4e batch==incr pos %d", p);
        double m = 0;
        for (int i = 0; i < c->n_vocab; i++) {
            double d = fabs((double)lb[i] - li[(size_t)p * c->n_vocab + i]);
            if (d > m)
                m = d;
        }
        report(lbl, m, 1e-5);
    }
    float *lp = malloc((size_t)2 * c->n_vocab * 4);
    for (int p = 0; p + 1 < T; p++) {
        replay_prefix(e, tokens, p);
        llm_pair(e, tokens[p], tokens[p + 1], p, lp);
        for (int col = 0; col < 2; col++) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "q4e pair==incr pos %d col %d", p, col);
            double m = 0;
            for (int i = 0; i < c->n_vocab; i++) {
                double d = fabs((double)lp[(size_t)col * c->n_vocab + i] -
                                li[(size_t)(p + col) * c->n_vocab + i]);
                if (d > m)
                    m = d;
            }
            report(lbl, m, 1e-5);
        }
    }
    free(lp);
    /* expert pool A/B (before the greedy generate, which leaves gpu_greedy
     * set and would divert llm_step away from writing logits) */
    run_q4e_pool_checks(e, tokens, T);
    /* stage-9 i-quant GEMV A/B: the quantized-upload / on-the-fly dequant
     * path must equal the host-dequant -> F32 GEMV correctness path
     * (bit-identical in the sim; a stub that skips experts would differ) */
    int iq_on = llm_q4e_iq_gemv_enabled();
    setenv("LLM_Q4E_IQ_GEMV_OFF", "1", 1);
    for (int p = 0; p < T; p++)
        llm_step(e, tokens[p], p, p == T - 1 ? lb : NULL);
    unsetenv("LLM_Q4E_IQ_GEMV_OFF");
    ocheck("q4e iq GEMV == F32 path (0 diff)",
           fdiff(lb, li + (size_t)(T - 1) * c->n_vocab, c->n_vocab) == 0.0);
    if (iq && getenv("LLM_SIM_OPS"))
        ocheck("q4e iq GEMV path active (quantized upload)", iq_on);
    /* stage-9 group GEMV A/B: one dispatch for all selected experts must
     * equal the per-expert launches BIT-EXACTLY (the matvec_group
     * encapsulation gate).  li above ran with the group path ON when the
     * model/cubin supports it; LLM_Q4E_IQ_GROUP_OFF=1 forces per-expert. */
    setenv("LLM_Q4E_IQ_GROUP_OFF", "1", 1);
    for (int p = 0; p < T; p++)
        llm_step(e, tokens[p], p, p == T - 1 ? lb : NULL);
    unsetenv("LLM_Q4E_IQ_GROUP_OFF");
    ocheck("q4e iq group GEMV == per-expert (0 diff)",
           fdiff(lb, li + (size_t)(T - 1) * c->n_vocab, c->n_vocab) == 0.0);
    if (grp_on && getenv("LLM_SIM_OPS"))
        ocheck("q4e iq group GEMV path active (one dispatch)",
               llm_q4e_iq_group_calls() > grp_c0);
    /* stage-9 device router A/B: softmax + top-k + renorm ON THE DEVICE
     * (read back only the k ids + k weights) must equal the host selection
     * path BIT-EXACTLY -- li above ran with the device router ON when the
     * kernel/model supports it; LLM_Q4E_DEV_ROUTE_OFF=1 forces host. */
    setenv("LLM_Q4E_DEV_ROUTE_OFF", "1", 1);
    for (int p = 0; p < T; p++)
        llm_step(e, tokens[p], p, p == T - 1 ? lb : NULL);
    unsetenv("LLM_Q4E_DEV_ROUTE_OFF");
    ocheck("q4e device route == host route (0 diff)",
           fdiff(lb, li + (size_t)(T - 1) * c->n_vocab, c->n_vocab) == 0.0);
    if (dr_on && getenv("LLM_SIM_OPS"))
        ocheck("q4e device route path active (k ids+weights readback)",
               llm_q4e_dev_route_calls() > dr_c0);
    /* stage-9 device indexer A/B: device block pooling (idx_pool) must
     * equal the host pooling BIT-EXACTLY -- li above ran with the device
     * indexer ON when the kernel/model supports it (identity regime here:
     * pooling runs, the dense selection is unchanged);
     * LLM_Q4E_IDX_DEV_OFF=1 forces the host path. */
    setenv("LLM_Q4E_IDX_DEV_OFF", "1", 1);
    for (int p = 0; p < T; p++)
        llm_step(e, tokens[p], p, p == T - 1 ? lb : NULL);
    unsetenv("LLM_Q4E_IDX_DEV_OFF");
    ocheck("q4e device indexer == host indexer (0 diff)",
           fdiff(lb, li + (size_t)(T - 1) * c->n_vocab, c->n_vocab) == 0.0);
    if (idxd_on && getenv("LLM_SIM_OPS"))
        ocheck("q4e device indexer path active (pool/score dispatch)",
               llm_q4e_idx_dev_calls() > idxd_c0);
    /* PLE A/B: with the gather / gate / conv disabled the logits must
     * differ (a no-op stub would pass the ref checks silently) */
    setenv("LLM_Q4E_PLE_OFF", "1", 1);
    for (int p = 0; p < T; p++)
        llm_step(e, tokens[p], p, p == T - 1 ? lb : NULL);
    unsetenv("LLM_Q4E_PLE_OFF");
    ocheck("q4e PLE active (logits differ with PLE off)",
           fdiff(lb, li + (size_t)(T - 1) * c->n_vocab, c->n_vocab) > 1e-6);
    int want = argmaxf(li + (size_t)(T_PROMPT - 1) * c->n_vocab, c->n_vocab);
    int got = -1, ngot = 0;
    llm_params gp = { 0 };
    gp.max_tokens = 1;
    gp.out_ids = &got;
    gp.n_out_ids = &ngot;
    gp.out_ids_cap = 1;
    llm_stats gs;
    int grc = llm_generate_ids(e, tokens, T_PROMPT, &gp, &gs);
    const float *gl = li + (size_t)(T_PROMPT - 1) * c->n_vocab;
    ocheck("q4e greedy generate~=logits argmax", grc == 0 && ngot == 1 &&
           got >= 0 && got < c->n_vocab && gl[got] >= gl[want] - 2e-3f);
    free(li); free(lr); free(lb);
}

/* qwen4exp long context (top_k=16, kpool=4): the lightning indexer leaves
 * its identity regime at pos 19 (n_pool > top_k/kpool = 4; identity holds
 * through pos 18).  (a) identity positions must stay BIT-identical to the
 * dense path (LLM_Q4E_IDX_OFF A/B replay, 0 diff); (b) long logits vs the
 * double reference across the boundary, with every tail phase, and deep in
 * the selection regime; (c) the selection must actually drop blocks (pos 99
 * differs from dense); pair==incr stays exact past the boundary. */
static void run_q4e_long_checks(llm_engine *e, const char *label)
{
    const llm_cfg *c = llm_config(e);
    int V = c->n_vocab, T = T_LONG;
    /* device-indexer activity for THIS model/cubin (before any A/B knob) */
    int idxd_on = llm_q4e_idx_dev_enabled();
    uint64_t idxd_c0 = llm_q4e_idx_dev_calls();
    printf("== %s: QSA indexer long ctx=%d ==\n", label, llm_ctx(e));
    int tokens[T_LONG];
    for (int p = 0; p < T; p++)
        tokens[p] = (p * 37 + 11) % V;
    float *li = malloc((size_t)T * V * 4);
    float *ld = malloc((size_t)T * V * 4);
    double *lr = malloc((size_t)V * 8);
    float *lp = malloc((size_t)2 * V * 4);
    if (!li || !ld || !lr || !lp)
        exit(1);
    for (int p = 0; p < T; p++)
        llm_step(e, tokens[p], p, li + (size_t)p * V);
    static const int at[] = { 17, 18, 19, 20, 41, 42, 63, T_LONG - 1 };
    for (size_t k = 0; k < sizeof(at) / sizeof(at[0]); k++) {
        int p = at[k];
        llm_ref_forward(e, tokens, p + 1, lr);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "q4e long logits pos %d vs double ref", p);
        report(lbl, max_diff(li + (size_t)p * V, lr, V), 2e-3);
    }
    /* dense A/B replay: identity positions bit-exact, selection active */
    setenv("LLM_Q4E_IDX_OFF", "1", 1);
    for (int p = 0; p < T; p++)
        llm_step(e, tokens[p], p, ld + (size_t)p * V);
    unsetenv("LLM_Q4E_IDX_OFF");
    double m = 0;
    for (int p = 0; p <= 18; p++) {
        double d = fdiff(li + (size_t)p * V, ld + (size_t)p * V, V);
        if (d > m)
            m = d;
    }
    ocheck("q4e identity == dense attention (0 diff)", m == 0.0);
    ocheck("q4e long selection active (pos 99 differs from dense)",
           fdiff(li + (size_t)(T - 1) * V, ld + (size_t)(T - 1) * V, V) >
           1e-6);
    /* stage-9 device indexer A/B: device pooling + scoring (idx_pool /
     * idx_scores, n_pool scores read back) must equal the host indexer
     * BIT-EXACTLY across the identity boundary and deep in the selection
     * regime -- bit-exact scores mean the host selection picks the same
     * cells, so the long-context selection is unchanged. */
    setenv("LLM_Q4E_IDX_DEV_OFF", "1", 1);
    for (int p = 0; p < T; p++)
        llm_step(e, tokens[p], p, ld + (size_t)p * V);
    unsetenv("LLM_Q4E_IDX_DEV_OFF");
    m = 0;
    for (int p = 0; p < T; p++) {
        double d = fdiff(li + (size_t)p * V, ld + (size_t)p * V, V);
        if (d > m)
            m = d;
    }
    ocheck("q4e device indexer == host indexer (0 diff, long ctx)", m == 0.0);
    if (idxd_on && getenv("LLM_SIM_OPS"))
        ocheck("q4e device indexer path active (long ctx)",
               llm_q4e_idx_dev_calls() > idxd_c0);
    /* pair==incr across the boundary and deep in the selection regime */
    static const int pat[] = { 17, 18, 62, T_LONG - 2 };
    for (size_t k = 0; k < sizeof(pat) / sizeof(pat[0]); k++) {
        int p = pat[k];
        replay_prefix(e, tokens, p);
        llm_pair(e, tokens[p], tokens[p + 1], p, lp);
        for (int col = 0; col < 2; col++) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "q4e long pair==incr pos %d col %d",
                     p, col);
            report(lbl, fdiff(lp + (size_t)col * V,
                              li + (size_t)(p + col) * V, V), 1e-5);
        }
    }
    free(li); free(ld); free(lr); free(lp);
}

/* Attention over many positions: with 4 query heads per KV head and plen
 * well past the kernel's stream count, every position stream runs several
 * rounds and the checked lengths straddle the points where the two halves of
 * a warp end unevenly. */
static void run_long_checks(llm_engine *e, const char *label)
{
    const llm_cfg *c = llm_config(e);
    printf("== %s: long sequence heads=%d/%d ctx=%d ==\n", label, c->n_head,
           c->n_head_kv, llm_ctx(e));
    static const int at[] = { 30, 31, 32, 33, 62, 63, 64, 65, T_LONG - 1 };
    int tokens[T_LONG];
    float *li = malloc((size_t)c->n_vocab * 4);
    double *lr = malloc((size_t)c->n_vocab * 8);
    unsigned k = 0;
    for (int p = 0; p < T_LONG; p++) {
        tokens[p] = (p * 37 + 11) % c->n_vocab;
        int want = k < sizeof(at) / sizeof(at[0]) && at[k] == p;
        llm_step(e, tokens[p], p, want ? li : NULL);
        if (!want)
            continue;
        llm_ref_forward(e, tokens, p + 1, lr);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "long logits pos %d vs double ref", p);
        report(lbl, max_diff(li, lr, c->n_vocab), 2e-3);
        k++;
    }
    free(li); free(lr);
}

/* Prompt KV reuse: every request must emit the ids of a fresh prefill
 * (LLM_KV_REUSE=0) while keeping exactly the expected prefix: the common
 * prefix with the previous prompt and output, short of the last prompt token
 * and of positions written by speculative steps. */
enum { R_A = 20, R_GEN = 12, R_KEEP = 6 };

typedef struct {
    const int *ids;
    int n, n_prompt;
    int bad;     /* > 0: the second draft of every bad-th proposal is wrong */
    int calls;
} ref_feed;

/* drafts the reference continuation, so every draft is accepted (unless
 * bad makes some of them wrong) */
static int ref_draft(void *user, const int *hist, int n, int *toks, int max_toks)
{
    ref_feed *r = user;
    (void)hist;
    int i = n - r->n_prompt, m = 0;
    int wrong = r->bad > 0 && r->calls++ % r->bad == 0;
    while (m < max_toks && i + m < r->n) {
        toks[m] = r->ids[i + m];
        if (wrong && m == (max_toks > 1 ? 1 : 0))
            toks[m] ^= 1;
        m++;
    }
    return m;
}

static int reuse_gen(llm_engine *e, const int *ids, int n, int *out,
                     llm_stats *st, ref_feed *draft)
{
    int n_out = 0;
    llm_params p = { 0 };
    p.max_tokens = R_GEN;
    p.out_ids = out;
    p.n_out_ids = &n_out;
    p.out_ids_cap = R_GEN;
    p.draft = draft ? ref_draft : NULL;
    p.draft_user = draft;
    if (llm_generate_ids(e, ids, n, &p, st))
        return -1;
    return n_out;
}

static void reuse_check(const char *what, int n_out, const int *out,
                        const int *ref, const llm_stats *st, int want)
{
    char lbl[96];
    snprintf(lbl, sizeof(lbl), "reuse %s: ids same as fresh", what);
    ocheck(lbl, n_out == R_GEN && !memcmp(out, ref, sizeof(int) * R_GEN));
    snprintf(lbl, sizeof(lbl), "reuse %s: %d cached (want %d)", what,
             st->prompt_cached, want);
    ocheck(lbl, st->prompt_cached == want);
}

static void run_reuse_checks(llm_engine *e, const char *label)
{
    int V = llm_config(e)->n_vocab;
    printf("== %s: prompt KV reuse ==\n", label);
    /* The expected prefix lengths below assume a single-column prefill, the
     * only case where a decode step writes what a fresh prefill would.  With
     * a multi-column prefill the kept prefix stops at the prompt's full
     * chunks, so pin LLM_PB=1 for these and check the default below. */
    const char *pb0 = getenv("LLM_PB");
    char pb_save[16] = "";
    if (pb0)
        snprintf(pb_save, sizeof(pb_save), "%s", pb0);
    setenv("LLM_PB", "1", 1);
    /* a: a prompt; c: a changed at position 7; b: an agent's next step, a
     * with the first R_KEEP ids of its output and R_KEEP new ids; d: b with
     * the first 4 ids of its output */
    enum { NB = R_A + 2 * R_KEEP, ND = NB + 4 };
    int a[R_A], c[R_A], b[NB], d[ND];
    int ra[R_GEN], rb[R_GEN], rc[R_GEN], rd[R_GEN], o[R_GEN];
    llm_stats st;
    for (int i = 0; i < R_A; i++)
        a[i] = c[i] = (i * 53 + 7) % V;
    c[7] = (c[7] + 1) % V;
    setenv("LLM_KV_REUSE", "0", 1);
    int ok = reuse_gen(e, a, R_A, ra, &st, NULL) == R_GEN;
    ocheck("reuse off: nothing cached", ok && st.prompt_cached == 0);
    memcpy(b, a, sizeof(a));
    memcpy(b + R_A, ra, R_KEEP * sizeof(int));
    for (int i = 0; i < R_KEEP; i++)
        b[R_A + R_KEEP + i] = (i * 29 + 3) % V;
    /* the new turn must break the match right after the kept output */
    b[R_A + R_KEEP] = (ra[R_KEEP] + 1) % V;
    ok &= reuse_gen(e, b, NB, rb, &st, NULL) == R_GEN;
    memcpy(d, b, sizeof(b));
    memcpy(d + NB, rb, 4 * sizeof(int));
    ok &= reuse_gen(e, d, ND, rd, &st, NULL) == R_GEN;
    ok &= reuse_gen(e, c, R_A, rc, &st, NULL) == R_GEN;
    ocheck("reuse off: fresh references", ok);
    unsetenv("LLM_KV_REUSE");

    int n = reuse_gen(e, a, R_A, o, &st, NULL);
    reuse_check("diverging prompt", n, o, ra, &st, 7);
    n = reuse_gen(e, a, R_A, o, &st, NULL);
    reuse_check("same prompt", n, o, ra, &st, R_A - 1);
    n = reuse_gen(e, b, NB, o, &st, NULL);
    reuse_check("prompt+output+turn", n, o, rb, &st, R_A + R_KEEP);
    llm_step(e, b[0], 0, NULL);
    n = reuse_gen(e, b, NB, o, &st, NULL);
    reuse_check("after llm_step", n, o, rb, &st, 0);
    /* with drafts of b's own output every multi-token step is accepted;
     * none of its positions may be kept (a machine without the multi-column
     * kernels decodes plainly, and then the whole output is kept) */
    ref_feed f = { rb, R_GEN, NB, 0, 0 };
    setenv("LLM_SPEC_FORCE", "1", 1);   /* also without multi-column kernels */
    n = reuse_gen(e, b, NB, o, &st, &f);
    unsetenv("LLM_SPEC_FORCE");
    reuse_check("speculative", n, o, rb, &st, NB - 1);
    int spec = st.spec_drafts > 0;
    printf("  (speculative decode %s)\n", spec ? "ran" : "unavailable");
    n = reuse_gen(e, d, ND, o, &st, NULL);
    reuse_check("after speculative", n, o, rd, &st, spec ? NB : ND - 1);

    /* default column count: a multi-column prefill rounds differently from a
     * single-column step, so the kept prefix must stop inside the prompt */
    if (pb0)
        setenv("LLM_PB", pb_save, 1);
    else
        unsetenv("LLM_PB");
    int rb_mc[R_GEN];
    /* the prefix above was written single-column: a column change drops it */
    n = reuse_gen(e, b, NB, o, &st, NULL);
    ocheck("reuse multi-col: column change drops the prefix",
           st.prompt_cached == 0);
    setenv("LLM_KV_REUSE", "0", 1);
    int ok_mc = reuse_gen(e, b, NB, rb_mc, &st, NULL) == R_GEN;
    unsetenv("LLM_KV_REUSE");
    n = reuse_gen(e, b, NB, o, &st, NULL);
    ocheck("reuse multi-col: ids same as fresh",
           ok_mc && n == R_GEN && !memcmp(o, rb_mc, sizeof(int) * R_GEN));
    ocheck("reuse multi-col: prefix stays in the prompt",
           st.prompt_cached > 0 && st.prompt_cached < NB);
}

/* MTP block (qwen35): its logits at each position must match the double
 * reference, the trunk having run through pos-1 with catch-up on */
static void run_mtp_checks(llm_engine *e, const char *label)
{
    const llm_cfg *c = llm_config(e);
    printf("== %s: MTP block ==\n", label);
    int tokens[T_SEQ];
    for (int p = 0; p < T_SEQ; p++)
        tokens[p] = (p * 37 + 11) % c->n_vocab;
    float *lm = malloc((size_t)c->n_vocab * 4);
    double *lr = malloc((size_t)c->n_vocab * 8);
    ocheck("MTP block loaded", llm_has_mtp(e) > 0 && llm_mtp(e, 1) == 0);
    for (int p = 0; p < T_SEQ; p++) {
        replay_prefix(e, tokens, p);
        int rc = llm_mtp_logits(e, tokens[p], p, lm);
        llm_ref_mtp(e, tokens, p + 1, lr);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "mtp logits pos %d vs double ref", p);
        report(lbl, rc == 0 ? max_diff(lm, lr, c->n_vocab) : 1e9, 2e-3);
    }
    /* position 0 again, the hidden row of a whole sequence still held:
     * nothing precedes position 0, so the block must read zeros */
    {
        int rc = llm_mtp_logits(e, tokens[0], 0, lm);
        llm_ref_mtp(e, tokens, 1, lr);
        report("mtp logits pos 0 after a sequence",
               rc == 0 ? max_diff(lm, lr, c->n_vocab) : 1e9, 2e-3);
    }
    /* after a three-token step that keeps n tokens, the block must read the
     * hidden row of the last kept one, its KV covering just the kept ones */
    float *lt = malloc((size_t)3 * c->n_vocab * 4);
    for (int p = 0; p + 2 < T_SEQ; p++)
        for (int n = 1; n <= 3 && p + n < T_SEQ; n++) {
            replay_prefix(e, tokens, p);
            llm_triple(e, tokens[p], tokens[p + 1], tokens[p + 2], p, lt);
            int rc = llm_keep(e, n);
            rc |= llm_mtp_logits(e, tokens[p + n], p + n, lm);
            llm_ref_mtp(e, tokens, p + n + 1, lr);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "mtp after keep %d of 3 at pos %d", n, p);
            report(lbl, rc == 0 ? max_diff(lm, lr, c->n_vocab) : 1e9, 2e-3);
        }
    free(lt);
    llm_mtp(e, 0);
    free(lm); free(lr);
}

static int mtp_gen(llm_engine *e, const int *ids, int n, int *out, int cap,
                   int (*draft)(void *, const int *, int, int *, int),
                   llm_stats *st)
{
    int n_out = 0;
    llm_params p = { 0 };
    p.max_tokens = cap;
    p.out_ids = out;
    p.n_out_ids = &n_out;
    p.out_ids_cap = cap;
    p.draft = draft;
    return llm_generate_ids(e, ids, n, &p, st) ? -1 : n_out;
}

/* drafting by the MTP block (with rollback of rejected drafts) must leave
 * the greedy output as it is; LLM_SPEC_FORCE runs the verify path without
 * the multi-column kernels the host sim lacks */
static void run_mtp_gen_checks(llm_engine *e, const char *label)
{
    printf("== %s: MTP drafting ==\n", label);
    if (!llm_has_device_argmax()) {
        printf("  skipped: no device argmax kernel, so greedy decode is on host "
               "and speculative drafting is off\n");
        return;
    }
    int V = llm_config(e)->n_vocab;
    enum { NP = 10, NG = 24 };
    int prompt[NP], ref[NG], o[NG];
    for (int i = 0; i < NP; i++)
        prompt[i] = (i * 41 + 7) % V;
    llm_stats st;
    int nref = mtp_gen(e, prompt, NP, ref, NG, NULL, &st);
    setenv("LLM_SPEC_FORCE", "1", 1);
    for (int k = 1; k <= 2; k++) {
        setenv("LLM_SPEC_K", k == 1 ? "1" : "2", 1);
        int n = mtp_gen(e, prompt, NP, o, NG, llm_draft_mtp, &st);
        char lbl[96];
        snprintf(lbl, sizeof(lbl), "mtp drafts k=%d: ids same as plain greedy", k);
        ocheck(lbl, nref == NG && n == nref &&
               !memcmp(o, ref, sizeof(int) * (size_t)NG));
        snprintf(lbl, sizeof(lbl), "mtp drafts k=%d: verified (%d drafted, "
                 "%d accepted)", k, st.spec_drafts, st.spec_accepted);
        ocheck(lbl, st.spec_drafts > 0);
    }
    /* the synthetic MTP head guesses at random, so its drafts fail; drafts
     * replaying the reference (every third proposal partly wrong) take the
     * accept paths, with the MTP catch-up running alongside */
    llm_mtp(e, 1);
    for (int k = 1; k <= 2; k++) {
        setenv("LLM_SPEC_K", k == 1 ? "1" : "2", 1);
        ref_feed f = { ref, NG, NP, 3, 0 };
        int n_out = 0;
        llm_params p = { 0 };
        p.max_tokens = NG;
        p.out_ids = o;
        p.n_out_ids = &n_out;
        p.out_ids_cap = NG;
        p.draft = ref_draft;
        p.draft_user = &f;
        int rc = llm_generate_ids(e, prompt, NP, &p, &st);
        char lbl[96];
        snprintf(lbl, sizeof(lbl), "replayed drafts k=%d, catch-up on: ids "
                 "same (%d/%d accepted)", k, st.spec_accepted, st.spec_drafts);
        ocheck(lbl, rc == 0 && n_out == NG && st.spec_accepted > 0 &&
               st.spec_accepted < st.spec_drafts &&
               !memcmp(o, ref, sizeof(int) * (size_t)NG));
    }
    llm_mtp(e, 0);
    unsetenv("LLM_SPEC_K");
    unsetenv("LLM_SPEC_FORCE");
}

/* qwen35 prompt reuse (Tandem's agent checkpoints).  Agent step k resends
 * the whole prompt: the rules S, the actions A1..A(k-1), then this step's
 * observation O_k.  Every request must emit the ids of a fresh prefill and
 * resume where the policy says: one action behind the divergence point, at
 * the checkpoint before the last token of a re-sent prompt, at the live
 * state for a full continuation; never at a checkpoint left past a
 * divergence; with MTP drafting only where the MTP block's KV is covered. */
enum { CK_S = 20, CK_A = 4, CK_O = 8, CK_GEN = 8, CK_MAX = 64 };

typedef struct {
    int ids[CK_MAX];
    int n;
    int ref[CK_GEN];   /* the ids of a fresh prefill */
} ck_prompt;

static void ck_agent(ck_prompt *p, int k, int V)
{
    p->n = 0;
    for (int i = 0; i < CK_S; i++)
        p->ids[p->n++] = (i * 7 + 3) % V;
    for (int a = 1; a < k; a++)
        for (int j = 0; j < CK_A; j++)
            p->ids[p->n++] = (a * 31 + j * 11 + 5) % V;
    for (int j = 0; j < CK_O; j++)
        p->ids[p->n++] = (k * 17 + j * 13 + 101) % V;
}

static void ck_step(llm_engine *e, const char *what, const ck_prompt *p,
                    int want, int mtp)
{
    int o[CK_GEN];
    llm_stats st;
    int n = mtp_gen(e, p->ids, p->n, o, CK_GEN, mtp ? llm_draft_mtp : NULL, &st);
    char lbl[96];
    snprintf(lbl, sizeof(lbl), "ckpt %s: ids same as fresh", what);
    ocheck(lbl, n == CK_GEN && !memcmp(o, p->ref, sizeof(o)));
    snprintf(lbl, sizeof(lbl), "ckpt %s: %d cached (want %d)", what,
             st.prompt_cached, want);
    ocheck(lbl, st.prompt_cached == want);
}

static void run_ckpt_checks(llm_engine *e, const char *label)
{
    int V = llm_config(e)->n_vocab;
    printf("== %s: prompt reuse by checkpoints ==\n", label);
    /* A checkpoint holds what a fresh prefill computes only under a
     * single-column prefill, so pin LLM_PB=1 for these checks. */
    const char *pb0 = getenv("LLM_PB");
    char pb_save[16] = "";
    if (pb0)
        snprintf(pb_save, sizeof(pb_save), "%s", pb0);
    setenv("LLM_PB", "1", 1);
    ck_prompt ag[5], c, x, y, z;
    for (int k = 1; k <= 4; k++)
        ck_agent(&ag[k], k, V);
    /* x, then y diverging from it at 30, then z sharing 36 tokens with y */
    x.n = 34;
    for (int i = 0; i < x.n; i++)
        x.ids[i] = (i * 13 + 7) % V;
    y.n = 40;
    memcpy(y.ids, x.ids, 30 * sizeof(int));
    for (int i = 30; i < y.n; i++)
        y.ids[i] = (i * 19 + 200) % V;
    z.n = 40;
    memcpy(z.ids, y.ids, 36 * sizeof(int));
    for (int i = 36; i < z.n; i++)
        z.ids[i] = (i * 23 + 50) % V;
    /* fresh references; c continues ag[4] with all it ran (its output but
     * the last token) and three more tokens */
    llm_stats st;
    setenv("LLM_KV_REUSE", "0", 1);
    for (int k = 1; k <= 4; k++)
        mtp_gen(e, ag[k].ids, ag[k].n, ag[k].ref, CK_GEN, NULL, &st);
    c = ag[4];
    for (int i = 0; i < CK_GEN - 1; i++)
        c.ids[c.n++] = ag[4].ref[i];
    for (int i = 0; i < 3; i++)
        c.ids[c.n++] = (i * 29 + 77) % V;
    ck_prompt *fresh[] = { &c, &x, &y, &z };
    for (int i = 0; i < 4; i++)
        mtp_gen(e, fresh[i]->ids, fresh[i]->n, fresh[i]->ref, CK_GEN, NULL, &st);
    unsetenv("LLM_KV_REUSE");
    setenv("LLM_CKPT_MIN", "4", 1);

    llm_step(e, 0, 0, NULL);   /* start without anything kept */
    ck_step(e, "agent step 1", &ag[1], 0, 0);
    ck_step(e, "agent step 2", &ag[2], 0, 0);
    ck_step(e, "agent step 3", &ag[3], CK_S, 0);
    ck_step(e, "agent step 4", &ag[4], CK_S + CK_A, 0);
    ck_step(e, "step 4 re-sent", &ag[4], ag[4].n - 1, 0);
    ck_step(e, "full continuation", &c, ag[4].n + CK_GEN - 1, 0);
    llm_step(e, 0, 0, NULL);
    ck_step(e, "after llm_step", &ag[4], 0, 0);

    llm_step(e, 0, 0, NULL);
    ck_step(e, "x", &x, 0, 0);
    ck_step(e, "y diverging at 30", &y, 0, 0);
    ck_step(e, "z, x's checkpoint at 33 stale", &z, 30, 0);

    /* MTP drafting resumes only where its block's KV is covered; without a
     * device argmax kernel greedy decode runs on the host and never drafts */
    if (llm_has_device_argmax()) {
        setenv("LLM_SPEC_FORCE", "1", 1);
        llm_step(e, 0, 0, NULL);
        ck_step(e, "plain step 1", &ag[1], 0, 0);
        ck_step(e, "plain step 2", &ag[2], 0, 0);
        ck_step(e, "mtp step 3, no MTP KV kept", &ag[3], 0, 1);
        ck_step(e, "mtp step 4", &ag[4], CK_S + CK_A, 1);
        ck_step(e, "plain step 4 re-sent", &ag[4], ag[4].n - 1, 0);
        unsetenv("LLM_SPEC_FORCE");
    } else {
        printf("  MTP checkpoint checks skipped: no device argmax kernel\n");
    }
    unsetenv("LLM_CKPT_MIN");
    if (pb0)
        setenv("LLM_PB", pb_save, 1);
    else
        unsetenv("LLM_PB");
}

static void resolve_cubin(const char *arg, char *path, size_t cap)
{
    /* --cubin is optional in the argument parser, so a missing image must
     * not reach strlen() */
    if (!arg || !arg[0]) {
        path[0] = '\0';
        return;
    }
    size_t alen = strlen(arg);
    if ((alen > 6 && strcmp(arg + alen - 6, ".cubin") == 0) ||
        (alen > 7 && strcmp(arg + alen - 7, ".fatbin") == 0) ||
        (alen > 8 && strcmp(arg + alen - 8, ".kfatbin") == 0) ||
        (alen > 4 && strcmp(arg + alen - 4, ".rvk") == 0) ||
        (alen > 4 && strcmp(arg + alen - 4, ".v3d") == 0) ||
        (alen > 5 && strcmp(arg + alen - 5, ".a100") == 0) ||
        (alen > 4 && strcmp(arg + alen - 4, ".q8b") == 0) ||
        (alen > 3 && strcmp(arg + alen - 3, ".m4") == 0) ||
        (alen > 8 && strcmp(arg + alen - 8, ".gfx1151") == 0))
        snprintf(path, cap, "%s", arg);
    else
        snprintf(path, cap, "%s/ops.cubin", arg);
}

/* LLM_ONLY=<comma-separated substrings> restricts --selftest to sections
 * whose family token contains one of the listed substrings, e.g.
 * LLM_ONLY=qwen35,qwen4exp runs just the qwen35/qwen4exp sections, and
 * LLM_ONLY=qwen catches every qwen variant. Unset/empty runs everything.
 * This is a diagnostic section selector only: it never alters a check,
 * just which sections execute, so a single family can be exercised in a
 * fresh process without the cumulative churn of the full suite. */
static int selftest_selected(const char *token)
{
    const char *only = getenv("LLM_ONLY");
    if (!only || !only[0])
        return 1;
    const char *p = only;
    while (*p) {
        const char *e = p;
        while (*e && *e != ',')
            e++;
        const char *s = p;
        while (s < e && *s == ' ')
            s++;
        const char *t = e;
        while (t > s && t[-1] == ' ')
            t--;
        if (t > s) {
            size_t n = (size_t)(t - s);
            for (const char *h = token; *h; h++) {
                if (!strncmp(h, s, n))
                    return 1;
            }
        }
        p = (*e == ',') ? e + 1 : e;
    }
    return 0;
}

static int selftest(const char *cubin_arg)
{
    char cubin[512];
    resolve_cubin(cubin_arg, cubin, sizeof(cubin));
    for (int fi = 0; fi < N_FAM; fi++) {
        if (!selftest_selected(fams[fi].arch))
            continue;
        for (int q = 0; q < 2; q++) {
            char path[128];
            snprintf(path, sizeof(path), "llm_selftest_%s_%s.gguf",
                     fams[fi].arch, q ? "quant" : "f32");
            lcg = 777;
            SYN_WRITE(path, syn_write(&fams[fi], path, q));
            llm_engine *e = llm_load(path, cubin, T_SEQ);
            if (!e) {
                printf("load failed: %s\n", path);
                return 1;
            }
            char label[96];
            snprintf(label, sizeof(label), "%s %s", fams[fi].arch,
                     q ? "quantized (Q4_K/Q6_K/F32)" : "F32");
            run_checks(e, label);
            llm_free(e);
            syn_remove(path);
        }
    }
    for (int q = 0; q < 2; q++) {
        if (!selftest_selected("gemma4"))
            continue;
        const char *path = "llm_selftest_gemma4.gguf";
        lcg = 777;
        SYN_WRITE(path, syn4_write(path, q));
        llm_engine *e = llm_load(path, cubin, T_SEQ);
        if (!e) {
            printf("load failed: %s\n", path);
            return 1;
        }
        run_checks(e, q ? "gemma4 quantized" : "gemma4 F32");
        llm_free(e);
        syn_remove(path);
    }
    for (int q = 0; q < 2; q++) {
        if (!selftest_selected("qwen35"))
            continue;
        const char *path = "llm_selftest_qwen35.gguf";
        lcg = 777;
        SYN_WRITE(path, syn35_write(path, q, T_SEQ, 1));
        llm_engine *e = llm_load(path, cubin, T_SEQ);
        if (!e) {
            printf("load failed: %s\n", path);
            return 1;
        }
        const char *lbl = q ? "qwen35 quantized (Q4_K/Q5_K/Q6_K/Q8_0/F32)" :
                              "qwen35 F32";
        run_checks(e, lbl);
        run_mtp_checks(e, lbl);
        llm_free(e);
        syn_remove(path);
    }
    /* Diagnostic isolation (LLM_ONLY=pk5): write the Q5_K packed fixture
     * alone in a fresh process, with NO llm_load / GPU setup and no prior
     * file at this path.  If the whole-system freeze reproduces here it is
     * intrinsic to the file-write path, independent of GPU and of any
     * preceding Q8_0 lifecycle. */
    if (selftest_selected("pk5")) {
        const char *path = "llm_selftest_qwen35_packed_embedding.gguf";
        lcg = 777;
        SYN_WRITE(path, syn35_write_with_embedding(path, 1, T_SEQ, 0, GGML_TYPE_Q5_K));
        remove(path);
    }
    const uint32_t packed_types[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q5_K };
    for (size_t i = 0; i < sizeof(packed_types) / sizeof(packed_types[0]); i++) {
        if (!selftest_selected("qwen35") && !selftest_selected("packed"))
            continue;
        const char *path = "llm_selftest_qwen35_packed_embedding.gguf";
        uint32_t type = packed_types[i];
        lcg = 777;
        SYN_WRITE(path, syn35_write_with_embedding(path, 1, T_SEQ, 0, type));
        llm_engine *e = llm_load(path, cubin, T_SEQ);
        if (!e) {
            remove(path);
            return 1;
        }
        run_checks(e, type == GGML_TYPE_Q8_0 ? "qwen35 Q8_0 tied head and Q/gate" :
                                               "qwen35 Q5_K tied head and Q/gate");
        llm_free(e);
        remove(path);
    }
    /* qwen4exp: F32 experts and every i-quant routed-expert type (stage-9
     * quantized iq*_gemv path + the dequant -> F32 GEMV correctness path
     * as A/B); the router / indexer / PLE / iq-GEMV unit checks need no
     * model */
    if (selftest_selected("qwen4exp")) {
        run_q4e_route_checks();
        run_q4e_idx_checks();
        run_q4e_ple_checks();
        run_q4e_iq_gemv_checks();
        run_q4e_iq_group_checks();
#ifdef KUDA_SIM
        run_q4e_dev_route_checks();
        run_q4e_dev_idx_checks();
#endif
    }
    static const struct { uint32_t t; const char *lbl; } evars[] = {
        { GGML_TYPE_F32,     "qwen4exp F32" },
        { GGML_TYPE_IQ2_XXS, "qwen4exp IQ2_XXS experts" },
        { GGML_TYPE_IQ2_XS,  "qwen4exp IQ2_XS experts" },
        { GGML_TYPE_IQ2_S,   "qwen4exp IQ2_S experts" },
        { GGML_TYPE_IQ3_XXS, "qwen4exp IQ3_XXS experts" },
        { GGML_TYPE_IQ3_S,   "qwen4exp IQ3_S experts" },
        { GGML_TYPE_IQ1_S,   "qwen4exp IQ1_S experts" },
        { GGML_TYPE_IQ1_M,   "qwen4exp IQ1_M experts" },
        { GGML_TYPE_IQ4_XS,  "qwen4exp IQ4_XS experts" },
        { GGML_TYPE_IQ4_NL,  "qwen4exp IQ4_NL experts" },
    };
    for (unsigned v = 0; v < sizeof(evars) / sizeof(evars[0]); v++) {
        if (!selftest_selected("qwen4exp"))
            continue;
        const char *path = "llm_selftest_qwen4exp.gguf";
        char spath[256];
        syn4e_shard_path(path, spath, sizeof(spath));
        lcg = 777;
        if (!syn4e_write(path, evars[v].t, T_SEQ, 2048)) {
            printf("cannot write %s\n", path);
            return 1;
        }
        llm_engine *e = llm_load(path, cubin, T_SEQ);
        if (!e) {
            printf("load failed: %s\n", path);
            return 1;
        }
        run_q4e_checks(e, evars[v].lbl, evars[v].t != GGML_TYPE_F32);
        llm_free(e);
        syn_remove(path);
        syn_remove(spath);
    }
    /* qwen4exp long context: a small indexer top_k so the block selection
     * leaves its identity regime early (pos 19); F32 experts keep the sim
     * runtime of the 100-token replays sane */
    if (selftest_selected("qwen4exp")) {
        const char *path = "llm_selftest_qwen4exp_long.gguf";
        char spath[256];
        syn4e_shard_path(path, spath, sizeof(spath));
        lcg = 777;
        if (!syn4e_write(path, GGML_TYPE_F32, T_LONG, 16)) {
            printf("cannot write %s\n", path);
            return 1;
        }
        llm_engine *e = llm_load(path, cubin, T_LONG);
        if (!e) {
            printf("load failed: %s\n", path);
            return 1;
        }
        run_q4e_long_checks(e, "qwen4exp long top_k=16");
        llm_free(e);
        syn_remove(path);
        syn_remove(spath);
    }
    T_H = 4 * T_KV;
    T_CTX = T_LONG;
    for (int q = 0; q < 2; q++) {
        if (!selftest_selected("llama"))
            continue;
        const char *path = "llm_selftest_long.gguf";
        lcg = 777;
        SYN_WRITE(path, syn_write(&fams[0], path, q));
        llm_engine *e = llm_load(path, cubin, T_LONG);
        if (!e) {
            printf("load failed: %s\n", path);
            return 1;
        }
        run_long_checks(e, q ? "llama quantized" : "llama F32");
        run_reuse_checks(e, q ? "llama quantized" : "llama F32");
        llm_free(e);
        syn_remove(path);
    }
    /* the recurrent state over a long sequence */
    for (int q = 0; q < 2; q++) {
        if (!selftest_selected("qwen35"))
            continue;
        const char *path = "llm_selftest_qwen35_long.gguf";
        lcg = 777;
        /* the quantized model also carries a trimmed draft head */
        SYN_WRITE(path, syn35_write(path, q, T_LONG, q ? 2 : 1));
        llm_engine *e = llm_load(path, cubin, T_LONG);
        if (!e) {
            printf("load failed: %s\n", path);
            return 1;
        }
        run_long_checks(e, q ? "qwen35 quantized" : "qwen35 F32");
        run_mtp_gen_checks(e, q ? "qwen35 quantized, draft head" : "qwen35 F32");
        run_ckpt_checks(e, q ? "qwen35 quantized" : "qwen35 F32");
        llm_free(e);
        syn_remove(path);
    }
    T_H = 4;
    T_CTX = T_SEQ;
    printf("selftest: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}

/* ---------------- generation ---------------- */

static char reply[65536];
static size_t reply_len;
static char outbuf[4096];
static size_t outbuf_len;
static int outbuf_tty = -1;

static void print_flush(void)
{
    if (outbuf_len) {
        fwrite(outbuf, 1, outbuf_len, stdout);
        outbuf_len = 0;
    }
    fflush(stdout);
}

static int print_cb(const char *piece, int32_t id, void *user)
{
    (void)user;
    size_t l = strlen(piece);
    if (outbuf_tty < 0)
        outbuf_tty = isatty(1) ? 1 : 0;
    if (outbuf_tty) {
        if (l)
            fwrite(piece, 1, l, stdout);
        fflush(stdout);
    } else {
        if (l > sizeof(outbuf) - outbuf_len)
            print_flush();
        if (l >= sizeof(outbuf)) {
            fwrite(piece, 1, l, stdout);
        } else if (l) {
            memcpy(outbuf + outbuf_len, piece, l);
            outbuf_len += l;
        }
        if (id < 0 || outbuf_len >= sizeof(outbuf) - 512)
            print_flush();
    }
    if (reply_len + l < sizeof(reply)) {
        memcpy(reply + reply_len, piece, l);
        reply_len += l;
        reply[reply_len] = 0;
    }
    return 0;
}

/* Tokens the rendered chat prompt takes, plus one for a template BOS. */
static int chat_prompt_len(llm_engine *e, const tok_msg *msgs, int n)
{
    static char text[65536];
    static int32_t ids[65536];
    tok *t = llm_tokenizer(e);
    int n_ids;

    if (!t || tok_chat(t, llm_chat_style(e), msgs, n, 1, text,
                       sizeof(text)) < 0)
        return -1;
    n_ids = tok_encode(t, text, ids, 65536);
    if (n_ids < 0)
        return -1;
    return n_ids + 1;
}

static void print_stats(const llm_stats *st)
{
    print_flush();
    const char *fin = st->finish == LLM_FINISH_STOP ? "stop" :
                      st->finish == LLM_FINISH_ABORT ? "abort" : "length";
    char cached[32] = "";
    if (st->prompt_cached)
        snprintf(cached, sizeof(cached), " (%d cached)", st->prompt_cached);
    printf("\n[%d prompt tok%s, %d gen tok, prefill %.0f ms, decode %.0f ms"
           " (%.2f tok/s), finish=%s]\n",
           st->prompt_tokens, cached, st->gen_tokens, st->prefill_ms,
           st->decode_ms,
           st->decode_ms > 0 ? st->decode_steps * 1000.0 / st->decode_ms : 0.0,
           fin);
    if (st->spec_drafts)
        printf("llm: spec draft %d, accepted %d (%.1f%%)\n", st->spec_drafts,
               st->spec_accepted,
               100.0 * st->spec_accepted / st->spec_drafts);
}

/* ---------------- long-context multi-turn dialogue ---------------- */

static char dlg_reply[65536];
static size_t dlg_len;
static int dlg_capture(const char *piece, int32_t id, void *user)
{
    (void)id; (void)user;
    size_t l = strlen(piece);
    if (dlg_len + l < sizeof(dlg_reply)) {
        memcpy(dlg_reply + dlg_len, piece, l);
        dlg_len += l;
        dlg_reply[dlg_len] = 0;
    }
    return 0;
}

/* --dialog "turn1||turn2||...": a growing conversation, each turn's prompt is
 * the whole history (long context); prefill resumes after the KV prefix kept
 * from the turn before unless LLM_KV_REUSE=0.  Two passes - spec off then on - must
 * produce identical assistant text; the on pass reports the per-turn draft
 * hit rate.  LLM_SPEC_K selects 1 (two-token) or 2 (three-token) verification. */
static int run_dialog(llm_engine *e, const char *turns, const char *system,
                      llm_params *p)
{
    char *buf = NULL;
    if (turns[0] == '@') {
        FILE *f = fopen(turns + 1, "rb");
        if (!f) { printf("dialog: cannot open %s\n", turns + 1); return 1; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        buf = malloc((size_t)sz + 1);
        sz = (long)fread(buf, 1, (size_t)sz, f);
        buf[sz] = 0;
        fclose(f);
        while (sz > 0 && (buf[sz-1] == '\n' || buf[sz-1] == '\r')) buf[--sz] = 0;
    } else {
        buf = strdup(turns);
    }
    const char *turn[32];
    int nt = 0;
    for (char *q = buf; *q && nt < 32; ) {
        turn[nt++] = q;
        char *sep = strstr(q, "||");
        if (!sep) break;
        *sep = 0;
        q = sep + 2;
    }
    char *ref[32] = { 0 };
    int bad = 0;
    long tot_draft = 0, tot_acc = 0;
    for (int pass = 0; pass < 2; pass++) {
        llm_lookup look;
        memset(&look, 0, sizeof(look));
        p->draft = pass ? llm_draft_lookup : NULL;
        p->draft_user = &look;
        p->temperature = 0;
        tok_msg msgs[64];
        int n_msg = 0;
        char *sysbuf = NULL;
        const char *sys = system;
        if (system && system[0] == '@') {
            FILE *f = fopen(system + 1, "rb");
            if (f) {
                fseek(f, 0, SEEK_END);
                long sz = ftell(f);
                fseek(f, 0, SEEK_SET);
                sysbuf = malloc((size_t)sz + 1);
                sz = (long)fread(sysbuf, 1, (size_t)sz, f);
                sysbuf[sz] = 0;
                fclose(f);
                while (sz > 0 && (sysbuf[sz-1] == '\n' || sysbuf[sz-1] == '\r'))
                    sysbuf[--sz] = 0;
                sys = sysbuf;
            }
        }
        if (sys && *sys) {
            msgs[n_msg].role = "system";
            msgs[n_msg].content = sys;
            n_msg++;
        }
        long pd = 0, pa = 0;
        for (int t = 0; t < nt; t++) {
            msgs[n_msg].role = "user";
            msgs[n_msg].content = turn[t];
            n_msg++;
            dlg_len = 0;
            dlg_reply[0] = 0;
            llm_stats st;
            if (llm_chat(e, msgs, n_msg, p, dlg_capture, NULL, &st)) {
                free(buf);
                return 1;
            }
            msgs[n_msg].role = "assistant";
            msgs[n_msg].content = strdup(dlg_reply);
            n_msg++;
            double rate = st.spec_drafts ?
                          100.0 * st.spec_accepted / st.spec_drafts : 0.0;
            printf("dialog pass %d turn %d ctx %d decode %.0f ms %.2f tok/s "
                   "draft %d accepted %d (%.1f%%) prefill %.0f ms cached %d\n",
                   pass, t, st.prompt_tokens, st.decode_ms,
                   st.decode_ms > 0 ? st.decode_steps * 1000.0 / st.decode_ms : 0.0,
                   st.spec_drafts, st.spec_accepted, rate, st.prefill_ms,
                   st.prompt_cached);
            if (pass) {
                pd += st.spec_drafts;
                pa += st.spec_accepted;
                if (!ref[t] || strcmp(ref[t], dlg_reply))
                    bad++;
            } else {
                ref[t] = strdup(dlg_reply);
            }
        }
        if (pass) {
            tot_draft = pd;
            tot_acc = pa;
        }
        for (int i = 0; i < n_msg; i++)
            if (msgs[i].role && !strcmp(msgs[i].role, "assistant"))
                free((void *)msgs[i].content);
        free(sysbuf);
    }
    printf("dialog: %d turns, spec draft %ld accepted %ld (%.1f%%), text %s\n",
           nt, tot_draft, tot_acc,
           tot_draft ? 100.0 * tot_acc / tot_draft : 0.0,
           bad ? "DIFFER" : "same");
    for (int t = 0; t < nt; t++)
        free(ref[t]);
    free(buf);
    return bad != 0;
}

/* ---------------- speculative decode A/B ---------------- */

/* test draft source: replays the ids of an earlier greedy pass, with every
 * bad-th proposal made wrong so the reject path runs too */
typedef struct {
    const int *ids;
    int n, n_prompt, bad;
    long calls;
} replay;

static int replay_draft(void *user, const int *hist, int n, int *toks, int max_toks)
{
    replay *r = user;
    (void)hist;
    int i = n - r->n_prompt, m = 0;
    while (m < max_toks && i + m < r->n) {
        int d = r->ids[i + m];
        if (m == 0 && r->bad > 0 && r->calls++ % r->bad == 0)
            d = d > 0 ? d - 1 : 1;
        toks[m++] = d;
    }
    return m;
}

/* LLM_SPEC_AB="off,0,2,lk,off": greedy passes over the one loaded model,
 * timed side by side.  "off" is the plain decode, "lk" drafts by prompt
 * lookup; a number N replays the first pass's ids as drafts with every Nth
 * one wrong (0: none wrong).  A trailing 'p' profiles the pass.  The first pass must be "off" (it records the ids)
 * and every later pass must emit the same ids.  The prompt is msgs (chat
 * template) when n_msg > 0, else the raw ids. */
static int spec_ab(llm_engine *e, const char *spec, const tok_msg *msgs,
                   int n_msg, const int *ids, int n_ids, llm_params *p)
{
    int cap = p->max_tokens, n_ref = 0, n_out = 0, n_prompt = 0, bad_ids = 0;
    int *ref = malloc((size_t)cap * sizeof(int));
    int *out = malloc((size_t)cap * sizeof(int));
    if (!ref || !out)
        return 1;
    p->temperature = 0;
    p->out_ids_cap = cap;
    const char *q = spec;
    for (int pass = 0; *q; pass++) {
        int off = !strncmp(q, "off", 3), lk = !strncmp(q, "lk", 2);
        long bad = 0;
        if (off) {
            q += 3;
        } else if (lk && pass) {
            q += 2;
            /* optional column count: lk2 = two-token, lk3 = three-token */
            if (*q == '2') { setenv("LLM_SPEC_K", "1", 1); q++; }
            else if (*q == '3') { setenv("LLM_SPEC_K", "2", 1); q++; }
        } else {
            char *end;
            bad = strtol(q, &end, 10);
            if (end == q || bad < 0 || pass == 0) {
                printf("spec_ab: bad pass list '%s'\n", spec);
                return 1;
            }
            q = end;
        }
        int prof = *q == 'p';
        q += prof;
        if (*q == ',')
            q++;
        else if (*q) {
            printf("spec_ab: bad pass list '%s'\n", spec);
            return 1;
        }
        replay r = { ref, n_ref, n_prompt, (int)bad, 0 };
        llm_lookup look;
        memset(&look, 0, sizeof(look));
        p->draft = off ? NULL : lk ? llm_draft_lookup : replay_draft;
        p->draft_user = lk ? (void *)&look : (void *)&r;
        p->out_ids = pass ? out : ref;
        p->n_out_ids = pass ? &n_out : &n_ref;
        *p->n_out_ids = 0;
        llm_set_prof(prof);
        llm_stats st;
        int rc = n_msg > 0 ?
                 llm_chat(e, msgs, n_msg, p, pass ? NULL : print_cb, NULL, &st) :
                 llm_generate_ids(e, ids, n_ids, p, &st);
        if (rc)
            return 1;
        if (!pass) {
            n_prompt = st.prompt_tokens;
            printf("\n");
        }
        int same = !pass || (n_out == n_ref &&
                             !memcmp(out, ref, (size_t)n_ref * sizeof(int)));
        bad_ids += !same;
        char label[32];
        if (off)
            snprintf(label, sizeof(label), "off");
        else if (lk)
            snprintf(label, sizeof(label), "lookup k%s",
                     getenv("LLM_SPEC_K") && atoi(getenv("LLM_SPEC_K")) >= 2 ? "3" : "2");
        else
            snprintf(label, sizeof(label), "replay/%ld", bad);
        printf("spec_ab %d %-10s prefill %.0f ms decode %.1f ms %.2f tok/s "
               "draft %d accepted %d ids %s\n", pass, label, st.prefill_ms,
               st.decode_ms,
               st.decode_ms > 0 ? st.decode_steps * 1000.0 / st.decode_ms : 0.0,
               st.spec_drafts, st.spec_accepted, same ? "same" : "DIFFER");
    }
    llm_set_prof(0);
    free(ref);
    free(out);
    return bad_ids != 0;
}

int llm_server_main(int argc, char **argv);

int main(int argc, char **argv)
{
    const char *mode = NULL, *model = NULL, *cubin = "ops.cubin";
    const char *gid_spec = NULL;
    const char *dialog_turns = NULL;
    int gid_max = 0;
    const char *prompt = "Give me a short introduction to large language models.";
    const char *system = NULL;
    int tokens = 64, ctx = 0, prof = 0, turn = 0, server = 0, port = 8080;
    int tokens_set = 0;
    int bench_pp = 128, bench_tg = 64;
    llm_params p;
    memset(&p, 0, sizeof(p));
    p.max_tokens = 64;
    const char *stops[8];
    int n_stop = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--synth") && i + 1 < argc) {
            const char *ev;
            if ((ev = getenv("SYN_E"))) T_E = atoi(ev);
            if ((ev = getenv("SYN_L"))) T_L = atoi(ev);
            if ((ev = getenv("SYN_KV"))) T_KV = atoi(ev);
            if ((ev = getenv("SYN_HD"))) T_HD = atoi(ev);
            if ((ev = getenv("SYN_FF"))) T_FF = atoi(ev);
            if ((ev = getenv("SYN_V"))) T_V = atoi(ev);
            T_H = 4 * T_KV;
            T_CTX = T_SEQ;
            if ((ev = getenv("SYN_CTX"))) T_CTX = atoi(ev);
            /* trailing KEY=VALUE overrides (device shells may not pass env):
               llm --synth out.gguf E=2048 L=16 KV=8 HD=64 FF=8192 V=128256 CTX=512 */
            for (int a = i + 2; a < argc; a++) {
                const char *eq = strchr(argv[a], '=');
                if (!eq) continue;
                int v = atoi(eq + 1);
                size_t kl = (size_t)(eq - argv[a]);
                if (kl == 1 && !strncmp(argv[a], "E", 1)) T_E = v;
                else if (kl == 1 && !strncmp(argv[a], "L", 1)) T_L = v;
                else if (kl == 2 && !strncmp(argv[a], "KV", 2)) T_KV = v;
                else if (kl == 2 && !strncmp(argv[a], "HD", 2)) T_HD = v;
                else if (kl == 2 && !strncmp(argv[a], "FF", 2)) T_FF = v;
                else if (kl == 1 && !strncmp(argv[a], "V", 1)) T_V = v;
                else if (kl == 3 && !strncmp(argv[a], "CTX", 3)) T_CTX = v;
            }
            T_H = 4 * T_KV;
            if (T_L > 64 || T_E <= 0 || T_V <= 0) {
                printf("synth: bad shape\n");
                return 1;
            }
            SYN_WRITE(argv[i + 1], syn_write(&fams[0], argv[i + 1], 1));
            printf("synth: %s E=%d L=%d FF=%d V=%d ctx=%d ok=1\n",
                   argv[i + 1], T_E, T_L, T_FF, T_V, T_CTX);
            return 0;
        }
        if (!strcmp(argv[i], "--synth4") && i + 1 < argc) {
            lcg = 777;
            SYN_WRITE(argv[i + 1], syn4_write(argv[i + 1], 1));
            printf("synth4: %s ok=1\n", argv[i + 1]);
            return 0;
        }
        if (!strcmp(argv[i], "--selftest") && i + 1 < argc) {
            mode = "selftest"; cubin = argv[++i];
        } else if (!strcmp(argv[i], "--gen") && i + 1 < argc) {
            mode = "gen"; model = argv[++i];
        } else if (!strcmp(argv[i], "--bench") && i + 1 < argc) {
            mode = "bench"; model = argv[++i];
        } else if (!strcmp(argv[i], "--pp") && i + 1 < argc) {
            bench_pp = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--tg") && i + 1 < argc) {
            bench_tg = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--gen-ids") && i + 3 < argc) {
            mode = "genids";
            model = argv[++i];
            gid_spec = argv[++i];
            gid_max = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--raw") && i + 1 < argc) {
            mode = "raw"; model = argv[++i];
        } else if (!strcmp(argv[i], "--dialog") && i + 1 < argc) {
            mode = "dialog"; model = argv[i + 1];
            dialog_turns = argv[i + 2 < argc ? i + 2 : i + 1];
            i += 2;
        } else if (!strcmp(argv[i], "-s"))
            server = 1;
        else if (!strcmp(argv[i], "--port") && i + 1 < argc)
            port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cubin") && i + 1 < argc)
            cubin = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc)
            prompt = argv[++i];
        else if (!strcmp(argv[i], "--system") && i + 1 < argc)
            system = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) {
            tokens = atoi(argv[++i]);
            tokens_set = 1;
        } else if (!strcmp(argv[i], "--ctx") && i + 1 < argc)
            ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc)
            p.temperature = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc)
            p.top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc)
            p.top_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc)
            p.seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--stop") && i + 1 < argc && n_stop < 8)
            stops[n_stop++] = argv[++i];
        else if (!strcmp(argv[i], "--prof"))
            prof = 1;
        else if (!strcmp(argv[i], "--ignore-eos"))
            llm_set_ignore_eos(1);
        else if (!strcmp(argv[i], "--turn"))
            turn = 1;
        else if (!model && argv[i][0] != '-')
            model = argv[i];
        else {
            printf("unknown arg: %s\n", argv[i]);
            return 1;
        }
    }
    if (!mode && !model) {
        printf("usage: llm <model.gguf> [options]          interactive chat\n"
               "       llm <model.gguf> -s [--port N]      OpenAI HTTP server\n"
               "       llm --selftest <cubin-dir|file>\n"
               "       llm --gen <model.gguf> [--cubin path] [--prompt text]\n"
               "           [--system text] [--turn] [--tokens N] [--ctx N]\n"
               "           [--temp F] [--top-p F] [--top-k N] [--seed N]\n"
               "           [--stop S] [--prof] [--ignore-eos]\n"
               "       llm --raw <model.gguf> --prompt text [options]\n"
               "       llm --bench <model.gguf> [--pp N] [--tg N] [--ctx N] [--cubin path] [--prof]\n");
        return 1;
    }
    if (mode && !strcmp(mode, "bench")) {
        char cp[512];
        resolve_cubin(cubin, cp, sizeof(cp));
        if (bench_pp <= 0) bench_pp = 128;
        if (bench_tg <= 0) bench_tg = 64;
        int bctx = ctx > 0 ? ctx : (bench_pp + bench_tg + 64);
        if (bctx < bench_pp + bench_tg + 8)
            bctx = bench_pp + bench_tg + 8;
        llm_set_prof(prof);
        struct timeval t0, t1;
        gettimeofday(&t0, NULL);
        llm_engine *e = llm_load(model, cp, bctx);
        gettimeofday(&t1, NULL);
        if (!e) return 1;
        double load_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 +
                         (t1.tv_usec - t0.tv_usec) / 1000.0;
        llm_set_ignore_eos(1);
        int *ids = (int *)malloc((size_t)bench_pp * sizeof(int));
        int *out = (int *)malloc((size_t)bench_tg * sizeof(int));
        if (!ids || !out) {
            free(ids); free(out);
            llm_free(e);
            return 1;
        }
        for (int k = 0; k < bench_pp; k++)
            ids[k] = 100 + (k % 128);
        int nout = 0;
        p.max_tokens = bench_tg;
        p.temperature = 0.0f;
        p.out_ids = out;
        p.n_out_ids = &nout;
        p.out_ids_cap = bench_tg;
        /* LLM_SPEC=1: same opt-in lookup drafting as the generate path, so
         * the bench can measure verified speculative decode throughput */
        llm_lookup look;
        memset(&look, 0, sizeof(look));
        const char *bspec = getenv("LLM_SPEC");
        if (bspec && bspec[0] == '1') {
            p.draft = llm_draft_lookup;
            p.draft_user = &look;
        }
        llm_stats st;
        int rc = llm_generate_ids(e, ids, bench_pp, &p, &st);
        double pp_tps = st.prefill_ms > 0 ? st.prompt_tokens * 1000.0 / st.prefill_ms : 0.0;
        double tg_tps = st.decode_ms > 0 ? st.decode_steps * 1000.0 / st.decode_ms : 0.0;
        printf("\n=== LLM BENCHMARK (%s, arch=%s, ctx=%d) ===\n",
               llm_name(e), llm_arch(e), llm_ctx(e));
        printf("  load : %8.1f ms\n", load_ms);
        printf("  pp%-3d: %8.1f ms (%7.2f tok/s)\n", st.prompt_tokens, st.prefill_ms, pp_tps);
        printf("  tg%-3d: %8.1f ms (%7.2f tok/s)\n", st.decode_steps, st.decode_ms, tg_tps);
        if (st.spec_drafts > 0)
            printf("  spec : %d drafted %d accepted\n",
                   st.spec_drafts, st.spec_accepted);
        fflush(stdout);
        free(ids);
        free(out);
        llm_free(e);
        return rc ? 1 : 0;
    }
    if (mode && !strcmp(mode, "genids")) {
        int ids[512], nid = 0;
        const char *q = gid_spec;
        while (*q && nid < 512) {
            ids[nid++] = (int)strtol(q, (char **)&q, 10);
            if (*q == ',') q++;
        }
        llm_engine *e = llm_load(model, cubin, ctx);
        if (!e) { printf("genids: load failed\n"); return 1; }
        llm_set_prof(getenv("LLM_PROF") != NULL);
        llm_set_ignore_eos(1);
        p.max_tokens = gid_max;
        const char *ab = getenv("LLM_SPEC_AB");
        if (ab && *ab) {
            int rc = spec_ab(e, ab, NULL, 0, ids, nid, &p);
            llm_free(e);
            return rc;
        }
        int *out = malloc((size_t)gid_max * sizeof(int));
        int nout = 0;
        p.out_ids = out;
        p.n_out_ids = &nout;
        p.out_ids_cap = gid_max;
        /* LLM_SPEC=1: verified lookup drafting; the ids must stay bit-exact
         * with the plain run (the verify path rejects every wrong draft) */
        llm_lookup glook;
        memset(&glook, 0, sizeof(glook));
        const char *gspec = getenv("LLM_SPEC");
        if (gspec && gspec[0] == '1') {
            p.draft = llm_draft_lookup;
            p.draft_user = &glook;
        }
        llm_stats st;
        int rc = llm_generate_ids(e, ids, nid, &p, &st);
        printf("genids: rc=%d prompt=%d out=%d decode %.1f ms (%.2f tok/s)\n",
               rc, nid, nout, st.decode_ms,
               st.decode_ms > 0 ? nout * 1000.0 / st.decode_ms : 0.0);
        printf("genids: prefill %.1f ms (%.2f tok/s), decode_steps=%d\n",
               st.prefill_ms,
               st.prefill_ms > 0 ? nid * 1000.0 / st.prefill_ms : 0.0,
               st.decode_steps);
        if (st.spec_drafts > 0)
            printf("genids: spec %d drafted %d accepted\n",
                   st.spec_drafts, st.spec_accepted);
        printf("genids: launch advisories=%lu\n", llm_launch_advisories());
        {
            unsigned long long db = gguf_read_bytes(), dn = gguf_read_ns();
            printf("genids: disk read %.2f GiB in %.1f ms (%.1f MiB/s)\n",
                   db / (1024.0 * 1024.0 * 1024.0), dn / 1e6,
                   dn > 0 ? db / (1024.0 * 1024.0) / (dn / 1e9) : 0.0);
        }
        {
            unsigned long nl = llm_launches();
            int toks = nid + nout;
            if (toks < 1) toks = 1;
            printf("genids: kernel launches=%lu over %d tokens (%.1f per token,"
                   " prefill included)\n", nl, toks, (double)nl / toks);
        }
        {
            double sb = (double)llm_stream_bytes();
            double tot_ms = st.prefill_ms + st.decode_ms;
            printf("genids: streamed %.2f GiB in %lu GEMV launches"
                   " (%.1f MiB/s over %.1f ms)\n",
                   sb / (1024.0 * 1024.0 * 1024.0), llm_stream_launches(),
                   tot_ms > 0 ? sb / (1024.0 * 1024.0) / (tot_ms / 1000.0) : 0.0,
                   tot_ms);
        }
        {
            uint64_t hits, misses, ev, rej, ins, ph, bu, bc;
            llm_q4e_pool_stats(&hits, &misses, &ev, &rej, &ins, &ph, &bu, &bc);
            printf("genids: pool hits=%llu misses=%llu hit_rate=%.3f "
                   "evict=%llu rejected=%llu inserts=%llu prewarm_hits=%llu "
                   "used=%lluKiB cap=%lluKiB\n",
                   (unsigned long long)hits, (unsigned long long)misses,
                   (hits + misses) ? (double)hits / (double)(hits + misses) : 0.0,
                   (unsigned long long)ev, (unsigned long long)rej,
                   (unsigned long long)ins, (unsigned long long)ph,
                   (unsigned long long)(bu >> 10), (unsigned long long)(bc >> 10));
        }
        printf("ids:");
        for (int i = 0; i < nout; i++) printf(" %d", out[i]);
        printf("\n");
        if (st.spec_drafts)
            printf("llm: spec draft %d, accepted %d\n", st.spec_drafts,
                   st.spec_accepted);
        free(out);
        llm_free(e);
        return rc;
    }
    if (mode && !strcmp(mode, "dialog")) {
        char cp[512];
        resolve_cubin(cubin, cp, sizeof(cp));
        llm_set_ignore_eos(1);
        p.max_tokens = tokens;
        llm_engine *e = llm_load(model, cp, ctx);
        if (!e) return 1;
        int rc = run_dialog(e, dialog_turns, system, &p);
        llm_free(e);
        return rc;
    }
    if (mode && !strcmp(mode, "selftest"))
        return selftest(cubin);
    if (server) {
        char portstr[16], ctxstr[16];
        snprintf(portstr, sizeof(portstr), "%d", port);
        snprintf(ctxstr, sizeof(ctxstr), "%d", ctx);
        char *sargv[8];
        int sn = 0;
        sargv[sn++] = (char *)"llm_server";
        sargv[sn++] = (char *)model;
        sargv[sn++] = (char *)"--cubin";
        sargv[sn++] = (char *)cubin;
        sargv[sn++] = (char *)"--port";
        sargv[sn++] = portstr;
        sargv[sn++] = (char *)"--ctx";
        sargv[sn++] = ctxstr;
        return llm_server_main(sn, sargv);
    }
    char cubin_path[512];
    resolve_cubin(cubin, cubin_path, sizeof(cubin_path));
    if (!cubin_path[0]) {
        fprintf(stderr, "llm: --cubin <image> is required\n");
        return 2;
    }
    llm_set_prof(prof);
    if (!mode && !tokens_set)
        tokens = 512;   /* interactive default */
    p.max_tokens = tokens;
    p.stop = stops;
    p.n_stop = n_stop;
    /* LLM_SPEC=1: greedy decode drafts by prompt lookup; LLM_SPEC=mtp: by
     * the model's MTP block (qwen35) */
    llm_lookup look;
    memset(&look, 0, sizeof(look));
    const char *spec = getenv("LLM_SPEC");
    if (spec && spec[0] == '1') {
        p.draft = llm_draft_lookup;
        p.draft_user = &look;
    }
    llm_engine *e = llm_load(model, cubin_path, ctx);
    if (!e)
        return 1;
    if (spec && !strcmp(spec, "mtp")) {
        if (llm_has_mtp(e))
            p.draft = llm_draft_mtp;
        else
            printf("llm: LLM_SPEC=mtp: the model has no MTP block\n");
    }
    llm_stats st;
    if (mode && !strcmp(mode, "raw")) {
        if (llm_complete(e, prompt, 1, &p, print_cb, NULL, &st))
            return 1;
        print_stats(&st);
        llm_free(e);
        return 0;
    }
    tok_msg msgs[64];
    int n_msg = 0;
    if (system) {
        msgs[n_msg].role = "system";
        msgs[n_msg].content = system;
        n_msg++;
    }
    if (mode && !turn) {
        msgs[n_msg].role = "user";
        msgs[n_msg].content = prompt;
        n_msg++;
        const char *ab = getenv("LLM_SPEC_AB");
        if (ab && *ab) {
            int rc = spec_ab(e, ab, msgs, n_msg, NULL, 0, &p);
            llm_free(e);
            return rc;
        }
        if (llm_chat(e, msgs, n_msg, &p, print_cb, NULL, &st))
            return 1;
        print_stats(&st);
        llm_free(e);
        return 0;
    }
    /* interactive multi-turn: read user lines, keep as much history as
     * the context holds (oldest exchanges are dropped first) */
    int ctx_n = llm_ctx(e);
    int first = n_msg;   /* index of the oldest non-system message */
    if (!tokens_set && tokens > ctx_n / 2)
        tokens = ctx_n / 2;
    printf("%s (%s, ctx %d) — type exit/quit to leave\n",
           llm_name(e), llm_arch(e), llm_ctx(e));
    static char replies[32][8192];
    static char lines[32][4096];
    char line[4096];
    int n_turn = 0;
    for (;;) {
        printf("user> ");
        fflush(stdout);
        if (console_getline(line, sizeof(line)) < 0)
            break;
        size_t l = strlen(line);
        if (!strcmp(line, "exit") || !strcmp(line, "quit"))
            break;
        if (!l)
            continue;
        while (n_msg + 2 > 64) {
            memmove(&msgs[first], &msgs[first + 2],
                    (size_t)(n_msg - first - 2) * sizeof(msgs[0]));
            n_msg -= 2;
        }
        int slot = n_turn % 32;
        snprintf(lines[slot], sizeof(lines[slot]), "%s", line);
        msgs[n_msg].role = "user";
        msgs[n_msg].content = lines[slot];
        n_msg++;
        int need = chat_prompt_len(e, msgs, n_msg);
        while (need > 0 && need + tokens > ctx_n && n_msg - first >= 3) {
            memmove(&msgs[first], &msgs[first + 2],
                    (size_t)(n_msg - first - 2) * sizeof(msgs[0]));
            n_msg -= 2;
            need = chat_prompt_len(e, msgs, n_msg);
        }
        if (need < 0 || need >= ctx_n) {
            printf("llm: message does not fit ctx %d\n", ctx_n);
            n_msg--;
            continue;
        }
        p.max_tokens = tokens < ctx_n - need ? tokens : ctx_n - need;
        reply_len = 0;
        reply[0] = 0;
        memset(&look, 0, sizeof(look));
        if (llm_chat(e, msgs, n_msg, &p, print_cb, NULL, &st))
            break;
        print_stats(&st);
        snprintf(replies[slot], sizeof(replies[slot]), "%s", reply);
        msgs[n_msg].role = "assistant";
        msgs[n_msg].content = replies[slot];
        n_msg++;
        n_turn++;
    }
    llm_free(e);
    return 0;
}
